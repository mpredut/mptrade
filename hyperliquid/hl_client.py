#!/usr/bin/env python3
"""
hl_client.py -- Hyperliquid client built on the official SDK.

Reads (unsigned Info API): prices, positions, open orders, and balances.
Trading (Exchange API, EIP-712 agent-wallet signature): place and cancel orders.

Model: long-only perpetuals; the HYPE perpetual is liquid. At low 1x leverage it
behaves approximately like spot with a distant liquidation price. "buy" opens or
increases a long position, while "TP" reduces it.

Run with the Python interpreter from the SDK virtual environment:
    python hl_bot.py
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import weakref

import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from botcore import (  # noqa: E402
    bind_attr_call,
    clean_scalar_str,
    coerce_dict_maps,
    exact_int,
    load_local_module,
    log,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
)

_common_mod = load_local_module(_HERE, "common")
from cachepaths import split_symbol_assets
from instrument_registry import casefold_get
from providers.ohlc_utils import resolve_ohlc_time_window_ms
from providers.order_ohlc_utils import (
    compute_post_only_maker_price,
    is_post_only_cross_refusal,
)
from providers.ssot_bridge import ProviderSsotBridgeMixin, should_raise_live_price_errors
from providers.ws_stream import mount_connect_retry

try:
    import eth_account
    from hyperliquid.info import Info
    from hyperliquid.exchange import Exchange
    from hyperliquid.utils import constants
    _SDK_OK = True
except Exception as _e:  # noqa: BLE001
    _SDK_OK = False
    _SDK_ERR = str(_e)


class HLError(Exception):
    pass


INFO_TIMEOUT_SECONDS = 10.0
EXCHANGE_TIMEOUT_SECONDS = 30.0


def _exact_int_in_range(val: object, lo: int = 0, hi: int | None = None) -> int | None:
    i = exact_int(val, default=None)
    if i is None or i < lo or (hi is not None and i > hi):
        return None
    return i


def _round_px(px: float, sz_decimals: int, is_perp: bool = True) -> float:
    """Round an HL price to 5 significant figures and at most (6/8 - szDecimals) decimals."""
    if isinstance(px, bool) or isinstance(sz_decimals, bool):
        raise ValueError("px and sz_decimals must not be boolean")
    px_finite = safe_float(px, default=None)
    if px_finite is None and not (isinstance(px, float) and (math.isnan(px) or math.isinf(px))):
        raise ValueError("px and sz_decimals must be finite numbers")
    dec_f = safe_float(sz_decimals, default=None)
    if dec_f is None:
        raise ValueError("px and sz_decimals must be finite numbers")
    dec_i = _exact_int_in_range(dec_f, 0)
    if dec_i is None:
        raise ValueError("sz_decimals must be a non-negative integer")
    if px_finite is None:
        return px
    px_f = safe_pos_float(px_finite, default=None)
    if px_f is None:
        return px_finite
    max_dec = (6 if is_perp else 8) - dec_i
    px_sig = safe_pos_float(f"{px_f:.5g}", default=px_f) or px_f  # five significant figures
    return round(px_sig, max(max_dec, 0))


def _validate_and_round_order_params(
    sz: object, px: object, dec_i: int | None, *, is_perp: bool
) -> tuple[float | None, float | None, str | None]:
    if isinstance(sz, bool) or isinstance(px, bool):
        return None, None, "invalid boolean order parameter"
    sz_f = safe_float(sz, default=None)
    px_f = safe_float(px, default=None)
    if sz_f is None or px_f is None or dec_i is None:
        return None, None, "invalid numeric order parameter"
    if sz_f <= 0 or px_f <= 0:
        return None, None, "invalid non-positive sz or px"
    scale = 10 ** dec_i if dec_i > 0 else 1
    sz_r = math.floor(sz_f * scale + 1e-9) / scale if dec_i > 0 else math.floor(sz_f + 1e-9) * 1.0
    px_r = _round_px(px_f, dec_i, is_perp=is_perp)
    if sz_r <= 0 or px_r <= 0:
        return None, None, "rounded sz or px is non-positive"
    return sz_r, px_r, None


def _first_exchange_status(res: object) -> object:
    """Return ``res['response']['data']['statuses'][0]`` when ``res['status'] == 'ok'``, else ``None``."""
    if not isinstance(res, dict) or res.get("status") != "ok":
        return None
    (resp_obj,) = coerce_dict_maps(res.get("response"))
    (data_obj,) = coerce_dict_maps(resp_obj.get("data"))
    statuses = data_obj.get("statuses") if isinstance(data_obj.get("statuses"), list) else []
    return statuses[0] if statuses else None


def _top_level_exchange_error(res: object) -> str | None:
    """Return a readable error string when a Hyperliquid exchange response fails at top level."""
    if not isinstance(res, dict) or res.get("status") == "ok":
        return None
    raw_resp = res.get("response")
    if raw_resp is not None:
        return clean_scalar_str(str(raw_resp)) or str(res)
    return str(res)


def _parse_order_response(res: object, *, include_avg_px: bool = False) -> tuple[bool, int | None, str]:
    """Extract (ok, oid, status_message) from a Hyperliquid Exchange.order payload."""
    st = _first_exchange_status(res)
    if not isinstance(st, dict):
        return False, None, str(res)
    if "resting" in st and isinstance(st["resting"], dict):
        return True, st["resting"].get("oid"), "resting"
    if "filled" in st and isinstance(st["filled"], dict):
        filled = st["filled"]
        msg = (
            f"filled {filled.get('totalSz')} @ {filled.get('avgPx')}"
            if include_avg_px
            else f"filled {filled.get('totalSz')}"
        )
        return True, filled.get("oid"), msg
    if "error" in st:
        return False, None, str(st["error"])
    return False, None, str(st)


def _force_timeout(api_obj, seconds: float = 30.0) -> None:
    """Force a default timeout and per-thread ``requests.Session`` isolation on ``api_obj``.

    The HL SDK does not set a read timeout, so a request on a dead keep-alive
    connection could otherwise block the process indefinitely without an error.
    Sharing one ``requests.Session`` across concurrent cacheManager/telemetry
    worker threads is also not guaranteed thread-safe; worker threads therefore
    receive their own cloned ``requests.Session`` with identical headers, retry
    policy, and automatic ``weakref.finalize`` cleanup on thread exit.
    """
    try:
        if getattr(api_obj, "timeout", None) is None:
            api_obj.timeout = seconds
        sess = api_obj.session
        owner_tid = threading.get_ident()
        tls = threading.local()
        orig = sess.request
        base_is_real_sess = isinstance(sess, requests.Session)

        def _close_sess(sess_obj: requests.Session) -> None:
            try:
                sess_obj.close()
            except Exception:
                pass

        def _get_worker_request_fn():
            if not base_is_real_sess or threading.get_ident() == owner_tid:
                return orig
            local_sess = getattr(tls, "session", None)
            if local_sess is None:
                local_sess = requests.Session()
                local_sess.headers.update(sess.headers)
                mount_connect_retry(local_sess)
                tls.session = local_sess
                try:
                    weakref.finalize(threading.current_thread(), _close_sess, local_sess)
                except TypeError:
                    pass
            return local_sess.request

        def _req(*a, **kw):
            if kw.get("timeout") is None:
                kw["timeout"] = seconds
            url = str(a[1] if len(a) > 1 else kw.get("url") or "")
            is_info_query = url.rstrip("/").endswith("/info")
            req_fn = _get_worker_request_fn()
            for attempt in range(3 if is_info_query else 1):
                resp = req_fn(*a, **kw)
                status_code = getattr(resp, "status_code", None)
                if not is_info_query or status_code not in (429, 500, 502, 503, 504) or attempt >= 2:
                    return resp
                close_fn = getattr(resp, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                time.sleep(0.25 * (attempt + 1))
            return resp

        sess.request = _req

        # Retry ONLY connection-establishment failures (connect), notably the
        # intermittent 'Failed to resolve api.hyperliquid.xyz' during VPN/resolver
        # blips: those happen BEFORE the request is sent, so a retry cannot double-
        # submit an order. Shared order-safe helper with its connect-only default
        # (read/status stay 0, so a POST that may already have reached the exchange is
        # never replayed). Shrinks the "blind" ticks the systemd-resolved cache alone
        # cannot fully prevent.
        mount_connect_retry(sess)
    except Exception:  # noqa: BLE001 -- do not block startup if SDK internals change
        pass


class HLClient:
    def __init__(self, secret_key: str | None = None, account_address: str | None = None,
                 mainnet: bool = True):
        if not _SDK_OK:
            raise HLError(f"Hyperliquid SDK unavailable: {_SDK_ERR} "
                          f"(run it with the python from .venv)")
        self.base = constants.MAINNET_API_URL if mainnet else constants.TESTNET_API_URL
        # Info fetches metadata in its constructor, so the timeout must be passed
        # during construction. Applying it afterwards leaves startup able to hang.
        self.info = Info(
            self.base, skip_ws=True, timeout=INFO_TIMEOUT_SECONDS,
        )
        _force_timeout(self.info, seconds=INFO_TIMEOUT_SECONDS)
        self.address = account_address
        self.exchange = None
        if secret_key:
            wallet = eth_account.Account.from_key(secret_key)
            self.address = account_address or wallet.address
            # Exchange also builds an Info client internally during construction.
            self.exchange = Exchange(
                wallet,
                self.base,
                account_address=self.address,
                timeout=EXCHANGE_TIMEOUT_SECONDS,
            )
            _force_timeout(self.exchange, seconds=EXCHANGE_TIMEOUT_SECONDS)
        self._meta_cache: dict[str, dict] = {}
        self._meta_lock = threading.Lock()

    @classmethod
    def public(cls, *, account_address: str | None = None,
               mainnet: bool = True) -> "HLClient":
        """Build an unsigned client; account reads may use a public address."""
        return cls(secret_key=None, account_address=account_address, mainnet=mainnet)

    # ----- metadata / prices --------------------------------------------------
    def _meta(self) -> dict:
        lock = getattr(self, "_meta_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._meta_lock = lock
        with lock:
            cached = getattr(self, "_meta_cache", None)
            if isinstance(cached, dict) and cached:
                return cached
        raw_meta = self.info.meta()
        universe = raw_meta.get("universe") if isinstance(raw_meta, dict) else None
        loaded = {
            a["name"]: a
            for a in (universe if isinstance(universe, list) else ())
            if isinstance(a, dict) and a.get("name")
        }
        with lock:
            if loaded:
                self._meta_cache = loaded
                return loaded
            cached = getattr(self, "_meta_cache", None)
            if not isinstance(cached, dict):
                cached = {}
                self._meta_cache = cached
            return cached

    @classmethod
    def _coin_candidates(cls, coin: object) -> tuple[str, ...]:
        if (c := clean_scalar_str(coin)) is None:
            return ()
        split = split_symbol_assets(c)
        base = split[0] if (split is not None and split[1] == "USDC") else c
        return (c,) if base.casefold() == c.casefold() else (c, base)

    @classmethod
    def _coin_candidate_cfs(cls, coin: str) -> set[str]:
        return {c.casefold() for c in cls._coin_candidates(coin)}

    def sz_decimals(self, coin: str) -> int:
        if clean_scalar_str(coin) is None:
            raise HLError(f"Missing size precision metadata for {coin}")
        cand_coins = self._coin_candidates(coin)
        meta = None
        try:
            meta_map = self._meta()
            meta = next((m for cand in cand_coins if (m := casefold_get(meta_map, cand)) is not None), None)
        except Exception:  # noqa: BLE001
            pass
        dec_i = _exact_int_in_range(meta.get("szDecimals") if isinstance(meta, dict) else None, 0, 18)
        if dec_i is not None:
            return dec_i
        try:
            spot_meta = self.info.spot_meta() if hasattr(self.info, "spot_meta") else {}
            cand_cfs = {c.casefold() for c in cand_coins}
            for token in (spot_meta or {}).get("tokens", []):
                if (
                    isinstance(token, dict)
                    and str(token.get("name") or "").casefold() in cand_cfs
                    and "szDecimals" in token
                ):
                    tdec_i = _exact_int_in_range(token["szDecimals"], 0, 18)
                    if tdec_i is not None:
                        return tdec_i
        except Exception:  # noqa: BLE001
            pass
        if not (isinstance(meta, dict) and "szDecimals" in meta):
            coin_to_asset = getattr(self.info, "coin_to_asset", None)
            asset_to_sz = getattr(self.info, "asset_to_sz_decimals", None)
            if isinstance(coin_to_asset, dict) and isinstance(asset_to_sz, dict):
                asset_id = next((v for c in cand_coins if (v := casefold_get(coin_to_asset, c)) is not None), None)
                if asset_id is None and isinstance(name_to_coin := getattr(self.info, "name_to_coin", None), dict):
                    for cand in cand_coins:
                        mapped = casefold_get(name_to_coin, f"{cand}/USDC") or casefold_get(name_to_coin, cand)
                        if isinstance(mapped, str) and (asset_id := casefold_get(coin_to_asset, mapped)) is not None:
                            break
                if asset_id in asset_to_sz:
                    adec_i = _exact_int_in_range(asset_to_sz[asset_id], 0, 18)
                    if adec_i is not None:
                        return adec_i
        raise HLError(f"Missing size precision metadata for {coin}")

    @staticmethod
    def _log_read_failure(label: str, exc: Exception, default=None):
        log(f"  ! {label} failed: {exc}")
        return default

    def _mid_for_key(self, key: str, label: str) -> float | None:
        if (key := clean_scalar_str(key)) is None:
            return None
        try:
            mids = self.info.all_mids()
            if not isinstance(mids, dict):
                return None
            return safe_pos_float(casefold_get(mids, key), None)
        except Exception as e:  # noqa: BLE001
            if should_raise_live_price_errors():
                raise
            return self._log_read_failure(f"{label}({key})", e)

    mid = bind_attr_call("_mid_for_key", label="mid")

    # ----- account (read-only, address only) ----------------------------------
    def _user_state(self) -> dict:
        if not self.address:
            raise HLError("HL_ACCOUNT_ADDRESS missing")
        st = self.info.user_state(self.address)
        if not isinstance(st, dict):
            raise HLError(f"Invalid user_state payload: {type(st).__name__}")
        return st

    def position_strict(self, coin: str) -> tuple[float, float]:
        """Return position data while propagating API errors.
        Use when code must distinguish no position (0) from unknown state, such as
        delta-neutral logic where a false zero could open a duplicate leg."""
        if (coin := clean_scalar_str(coin)) is None:
            return 0.0, 0.0
        cand_cfs = self._coin_candidate_cfs(coin)
        p = next(
            (
                pos
                for ap in (self._user_state().get("assetPositions") or [])
                if isinstance(ap, dict)
                and isinstance(pos := ap.get("position"), dict)
                and str(pos.get("coin") or "").casefold() in cand_cfs
            ),
            None,
        )
        if p is not None:
            raw_szi = p.get("szi")
            raw_entry = p.get("entryPx")
            if isinstance(raw_szi, bool) or isinstance(raw_entry, bool):
                raise HLError(f"Invalid boolean position state for {coin}")
            szi = safe_float(0.0 if raw_szi is None else raw_szi, default=None)
            entry = safe_nonneg_float(0.0 if raw_entry is None else raw_entry, default=None)
            if szi is None or entry is None:
                raise HLError(f"Invalid numeric position state for {coin}")
            return szi, entry
        return 0.0, 0.0

    def position(self, coin: str) -> tuple[float, float]:
        """Return (szi, entryPx) for a coin, where szi>0 is long.
        Return (0, 0) when no position exists or after a logged API error."""
        try:
            return self.position_strict(coin)
        except HLError:
            raise
        except Exception as e:  # noqa: BLE001
            log(f"  ! position({coin}) failed: {e}")
        return 0.0, 0.0

    def open_orders_strict(self, coin: str | None = None) -> list[dict]:
        """Return open orders while propagating API errors."""
        if not self.address:
            raise HLError("HL_ACCOUNT_ADDRESS missing")
        cand_cfs: set[str] | None = None
        if coin is not None:
            if clean_scalar_str(coin) is None:
                return []
            cand_cfs = self._coin_candidate_cfs(coin)
        oo = self.info.open_orders(self.address)
        if not isinstance(oo, list):
            raise HLError(f"Invalid open_orders payload: {type(oo).__name__}")
        return [
            o for o in oo
            if isinstance(o, dict) and (cand_cfs is None or str(o.get("coin") or "").casefold() in cand_cfs)
        ]

    def open_orders(self, coin: str | None = None) -> list[dict]:
        if not self.address:
            return []
        try:
            return self.open_orders_strict(coin)
        except Exception as e:  # noqa: BLE001
            return self._log_read_failure("open_orders", e, [])

    # ----- SPOT + funding reads -----------------------------------------------
    def resolve_spot_pair(self, token: str) -> str | None:
        """Resolve a TOKEN/USDC spot pair (@index) from spotMeta for any token,
        such as HYPE -> @107, USOL -> @156, or PURR -> PURR/USDC."""
        if (token_clean := clean_scalar_str(token)) is None:
            return None
        cand_tokens = self._coin_candidates(token_clean)
        try:
            m = self.info.spot_meta()
            if isinstance(m, dict):
                tokens = {
                    t.get("name"): t.get("index")
                    for t in (m.get("tokens") or [])
                    if isinstance(t, dict)
                }
                usdc = casefold_get(tokens, "USDC")
                ti = next((v for cand in cand_tokens if (v := casefold_get(tokens, cand)) is not None), None)
                if ti is not None and usdc is not None:
                    for u in (m.get("universe") or []):
                        if isinstance(u, dict) and u.get("tokens") == [ti, usdc]:
                            return u.get("name")
        except Exception as e:  # noqa: BLE001
            log(f"  ! resolve_spot_pair({token_clean}) failed: {e}")
        name_to_coin = getattr(self.info, "name_to_coin", None)
        if isinstance(name_to_coin, dict):
            for cand in cand_tokens:
                mapped = casefold_get(name_to_coin, f"{cand}/USDC") or casefold_get(name_to_coin, cand)
                if (mapped_s := clean_scalar_str(mapped)) is not None:
                    return mapped_s
        return None

    spot_mid = bind_attr_call("_mid_for_key", label="spot_mid")

    def funding_rate(self, coin: str) -> float | None:
        """Return the current hourly perpetual funding rate; positive means longs pay shorts."""
        if (coin_clean := clean_scalar_str(coin)) is None:
            return None
        cand_cfs = self._coin_candidate_cfs(coin_clean)
        try:
            meta, ctxs = self.info.meta_and_asset_ctxs()
            universe = (meta.get("universe") or []) if isinstance(meta, dict) else []
            if not isinstance(ctxs, list):
                return None
            for i, a in enumerate(universe):
                if (
                    isinstance(a, dict)
                    and str(a.get("name") or "").casefold() in cand_cfs
                    and i < len(ctxs)
                    and isinstance(ctxs[i], dict)
                ):
                    return safe_float(ctxs[i].get("funding"), None)
        except Exception as e:  # noqa: BLE001
            return self._log_read_failure(f"funding_rate({coin_clean})", e)
        return None

    def candles(self, coin: str, interval: str = "1h", lookback_hours: int = 60) -> list[dict]:
        """Return OHLCV candles for trend indicators."""
        if (coin := clean_scalar_str(coin)) is None or (interval := clean_scalar_str(interval)) is None:
            return []
        try:
            _, start, end, _ = resolve_ohlc_time_window_ms(lookback_hours=lookback_hours)
        except ValueError:
            return []
        try:
            res = self.info.candles_snapshot(coin, interval, start, end)
            return [x for x in res if isinstance(x, dict)] if isinstance(res, list) else []
        except Exception as e:  # noqa: BLE001
            return self._log_read_failure(f"candles({coin})", e, [])

    def spot_order(self, pair: str, is_buy: bool, sz: float, px: float,
                   sz_decimals: int = 2,
                   cloid: str | None = None,
                   is_market: bool = False,
                   tif: str | None = None) -> tuple[bool, int | None, str]:
        """Place a spot limit or market IOC order; pair is the @index name such as @107."""
        if not self.exchange:
            raise HLError("No agent wallet (HL_SECRET_KEY)")
        if (pair := clean_scalar_str(pair)) is None:
            return False, None, "invalid pair"
        if not isinstance(is_buy, bool):
            return False, None, "invalid non-boolean is_buy"
        if not isinstance(is_market, bool):
            return False, None, "invalid non-boolean is_market"
        if tif is not None and (tif := clean_scalar_str(tif)) is None:
            return False, None, "invalid tif"
        if isinstance(sz_decimals, bool):
            return False, None, "invalid boolean order parameter"
        dec_raw = _exact_int_in_range(sz_decimals, 0)
        sz, px, err = _validate_and_round_order_params(
            sz, px, min(dec_raw, 18) if dec_raw is not None else None, is_perp=False
        )
        if err is not None:
            return False, None, err
        order_tif = tif or ("Ioc" if is_market else "Gtc")
        try:
            kwargs = {}
            if cloid is not None:
                # The official SDK requires a Cloid object rather than a raw hex string.
                from hyperliquid.utils.types import Cloid
                kwargs["cloid"] = Cloid.from_str(cloid)
            res = self.exchange.order(
                pair, is_buy, sz, px, {"limit": {"tif": order_tif}}, **kwargs,
            )
        except Exception as e:  # noqa: BLE001
            return False, None, str(e)
        return _parse_order_response(res, include_avg_px=True)

    def modify_spot_order(
        self,
        oid: int,
        pair: str,
        is_buy: bool,
        sz: float,
        px: float,
        sz_decimals: int = 2,
        cloid: str | None = None,
        tif: str | None = None,
    ) -> tuple[bool, int | None, str]:
        """Modify a resting spot limit order via Hyperliquid's batchModify endpoint (cancel + place, not atomic)."""
        if not self.exchange:
            raise HLError("No agent wallet (HL_SECRET_KEY)")
        if (pair := clean_scalar_str(pair)) is None:
            return False, None, "invalid pair"
        oid_i = _exact_int_in_range(oid, 1) if not isinstance(oid, bool) else None
        if oid_i is None:
            return False, None, "invalid oid"
        if not isinstance(is_buy, bool):
            return False, None, "invalid non-boolean is_buy"
        if tif is not None and (tif := clean_scalar_str(tif)) is None:
            return False, None, "invalid tif"
        if isinstance(sz_decimals, bool):
            return False, None, "invalid boolean order parameter"
        dec_raw = _exact_int_in_range(sz_decimals, 0)
        sz_r, px_r, err = _validate_and_round_order_params(
            sz, px, min(dec_raw, 18) if dec_raw is not None else None, is_perp=False
        )
        if err is not None:
            return False, None, err
        order_tif = tif or "Alo"
        try:
            cloid_obj = None
            if cloid is not None:
                from hyperliquid.utils.types import Cloid
                cloid_obj = Cloid.from_str(cloid)
            res = self.exchange.modify_order(
                oid_i,
                pair,
                is_buy,
                sz_r,
                px_r,
                {"limit": {"tif": order_tif}},
                reduce_only=False,
                cloid=cloid_obj,
            )
        except Exception as e:  # noqa: BLE001
            return False, None, str(e)
        st = _first_exchange_status(res)
        if st == "success":
            return True, None, "modified"
        return _parse_order_response(res, include_avg_px=True)

    # ----- signed trading -----------------------------------------------------
    def set_leverage(self, coin: str, leverage: int) -> None:
        if not self.exchange or (coin_clean := clean_scalar_str(coin)) is None:
            return
        lev_i = _exact_int_in_range(leverage, 1)
        if lev_i is None:
            return
        try:
            self.exchange.update_leverage(lev_i, coin_clean, is_cross=True)
            log(f"  [HL] leverage {coin_clean} set to {lev_i}x")
        except Exception as e:  # noqa: BLE001
            log(f"  ! set_leverage failed: {e}")

    def place_limit(self, coin: str, is_buy: bool, sz: float, px: float,
                    reduce_only: bool = False, *, post_only: bool = True) -> tuple[bool, int | None, str]:
        """Place an ALO (Post-Only) or GTC LIMIT order and return (ok, oid, message)."""
        if not self.exchange:
            raise HLError("No agent wallet (HL_SECRET_KEY) -- orders cannot be placed")
        if (coin := clean_scalar_str(coin)) is None:
            return False, None, "invalid coin"
        if not isinstance(is_buy, bool) or not isinstance(reduce_only, bool) or not isinstance(post_only, bool):
            return False, None, "invalid non-boolean is_buy or reduce_only"
        if isinstance(sz, bool) or isinstance(px, bool):
            return False, None, "invalid boolean order parameter"
        if safe_float(sz, default=None) is None or safe_float(px, default=None) is None:
            return False, None, "invalid numeric order parameter"
        if safe_float(sz, default=0.0) <= 0 or safe_float(px, default=0.0) <= 0:
            return False, None, "invalid non-positive sz or px"
        sz, px, err = _validate_and_round_order_params(
            sz, px, self.sz_decimals(coin), is_perp=True
        )
        if err is not None:
            return False, None, err
        order_tif = "Alo" if post_only else "Gtc"
        try:
            res = self.exchange.order(coin, is_buy, sz, px,
                                      {"limit": {"tif": order_tif}}, reduce_only=reduce_only)
        except Exception as e:  # noqa: BLE001
            return False, None, str(e)
        ok, oid, msg = _parse_order_response(res, include_avg_px=True)
        if not ok and post_only and is_post_only_cross_refusal(msg):
            sz_d = self.sz_decimals(coin)
            retry_px = compute_post_only_maker_price(
                "BUY" if is_buy else "SELL",
                px,
                current_price=ProviderSsotBridgeMixin.read_passive_ssot_current_price(coin),
                round_price_fn=lambda p: _validate_and_round_order_params(
                    sz, p, sz_d, is_perp=True
                )[1],
            )
            sz_r, px_r, err_r = _validate_and_round_order_params(
                sz, retry_px, sz_d, is_perp=True
            )
            if err_r is None and px_r != px:
                log(
                    f"  [HL] post-only {coin} {'BUY' if is_buy else 'SELL'} rejected at {px}; "
                    f"stepping passive maker price to {px_r}"
                )
                try:
                    res = self.exchange.order(
                        coin, is_buy, sz_r, px_r,
                        {"limit": {"tif": "Alo"}}, reduce_only=reduce_only
                    )
                    return _parse_order_response(res, include_avg_px=True)
                except Exception as e_retry:  # noqa: BLE001
                    return False, None, str(e_retry)
        return ok, oid, msg

    def last_cancel_error_detail(self) -> tuple[str, str] | None:
        """Return ``(kind, message)`` for the last failed ``cancel`` call on this thread."""
        tls = getattr(self, "_last_cancel_tls", None)
        return getattr(tls, "detail", None) if tls is not None else None

    def cancel(self, coin: str, oid: int) -> bool:
        def _record_detail(detail: tuple[str, str] | None) -> None:
            tls = getattr(self, "_last_cancel_tls", None)
            if tls is None:
                tls = threading.local()
                try:
                    setattr(self, "_last_cancel_tls", tls)
                except Exception:  # noqa: BLE001
                    return
            tls.detail = detail

        _record_detail(None)
        if (
            not self.exchange
            or (coin := clean_scalar_str(coin)) is None
            or oid is None
            or isinstance(oid, bool)
        ):
            return False
        if isinstance(oid, str) and not oid.strip().removesuffix(".0").lstrip("+").isdigit():
            return False
        oid_i = _exact_int_in_range(oid, 1)
        if oid_i is None:
            return False
        try:
            res = self.exchange.cancel(coin, oid_i)
            st = _first_exchange_status(res)
            if st is None:
                if (top_err := _top_level_exchange_error(res)):
                    _record_detail(("venue_rejected", str(top_err)))
                    log(f"  ! cancel oid={oid} rejected: {top_err}")
                return False
            if st == "success":
                return True
            if isinstance(st, dict) and "error" in st:
                _record_detail(("venue_rejected", str(st["error"])))
                log(f"  ! cancel oid={oid} rejected: {st['error']}")
                return False
            if isinstance(st, str) and "error" in st.lower():
                _record_detail(("venue_rejected", str(st)))
                log(f"  ! cancel oid={oid} rejected: {st}")
                return False
            return True
        except Exception as e:  # noqa: BLE001
            _record_detail(("transport_error", f"{e.__class__.__name__}: {e}"))
            log(f"  ! cancel failed: {e}")
            return False
