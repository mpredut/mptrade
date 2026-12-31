
import time
import sys
import threading
import signal

#### MYLIB
from botcore import (
    _parse_bool_flag,
    clean_scalar_str,
    clean_upper_scalar,
    load_dotenv,
    normalize_scalar_order_id,
    safe_nonneg_float,
    safe_pos_float,
)
from cachepaths import ensure_quote_suffix
import instrument_registry as sym

from .bapi_client import client
from . import bapi_ws
from providers import order_id_context as rc
from providers.order_ohlc_utils import (
    filter_and_normalize_open_orders,
    iter_expired_open_order_ids,
)
from providers.quantity import format_fixed_decimal
from providers.ssot_bridge import ProviderSsotBridgeMixin, should_raise_live_price_errors

load_dotenv()

stop = False

# Function to handle Ctrl+C and shut down the WebSocket properly
def signal_handler(sig, frame):
    global stop
    stop = True
    print("Shutting down...")
    bapi_ws.bapi_ws_manager.stop()
    sys.exit(0)


try:
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, signal_handler)
except (ValueError, AttributeError):
    pass

_normalize_side = sym._normalize_ordertype


def update_price(symbol):
    """Fetch one live REST quote directly from Binance, failing closed on error."""
    if (symbol := clean_upper_scalar(symbol)) is None:
        return None
    try:
        ticker = client.get_symbol_ticker(symbol=symbol)
        if not isinstance(ticker, dict):
            raise ValueError(f"invalid ticker payload: {ticker!r}")
        if "symbol" in ticker:
            resp_sym = clean_upper_scalar(ticker.get("symbol"))
            if resp_sym != symbol:
                raise ValueError(
                    f"ticker symbol mismatch: requested {symbol}, got {ticker.get('symbol')!r}"
                )
        raw_px = ticker.get("price")
        price = safe_pos_float(raw_px, default=None)
        if price is None:
            raise ValueError(f"invalid ticker price: {raw_px!r}")
        return price
    except Exception as e:
        if should_raise_live_price_errors():
            raise
        print("update_price: An unexpected error occurred: " + str(e))
        return None


def get_current_price(symbol):
    """Return a live REST quote without any hidden in-memory cache."""
    if (symbol := clean_upper_scalar(symbol)) is None:
        return None
    return update_price(symbol)


def get_free_and_locked_balance(asset: str):
    """Return atomic ``(free, locked)`` Binance balance from a single ``get_asset_balance`` read, or ``None`` on error."""
    try:
        asset_u = clean_upper_scalar(asset)
        if asset_u is None:
            return None
        asset_info = client.get_asset_balance(asset=asset_u)
        info_d = asset_info or {}
        raw_free = info_d.get("free", 0)
        raw_locked = info_d.get("locked", 0)
        if isinstance(raw_free, bool):
            raise TypeError(f"invalid boolean free balance: {raw_free!r}")
        if isinstance(raw_locked, bool):
            raise TypeError(f"invalid boolean locked balance: {raw_locked!r}")
        free_val = safe_nonneg_float(raw_free, default=None)
        if free_val is None:
            raise ValueError(f"invalid free balance: {raw_free!r}")
        locked_val = safe_nonneg_float(raw_locked, default=None) if "locked" in info_d else 0.0
        return (free_val, locked_val)
    except Exception as e:
        print(f"get_free_balance: Error for {asset}: {e}")
        return None


def get_free_balance(asset: str):
    pair = get_free_and_locked_balance(asset)
    return pair[0] if pair is not None else None


_DEFAULT_GET_FREE_BALANCE = get_free_balance


def get_account_assets_balances(raise_errors=False):
    raise_errors = _parse_bool_flag(raise_errors, False)
    try:
        account = client.get_account()
        balances = (account.get("balances") if isinstance(account, dict) else None) or []
        result = []
        for balance in balances:
            if not isinstance(balance, dict):
                raise TypeError(f"invalid balance entry: {balance!r}")
            raw_free = balance.get("free", 0.0)
            raw_locked = balance.get("locked", 0.0)
            if isinstance(raw_free, bool) or isinstance(raw_locked, bool):
                raise TypeError(f"invalid boolean balance fields: {balance!r}")
            free_qty = safe_nonneg_float(raw_free, default=None)
            locked_qty = safe_nonneg_float(raw_locked, default=None)
            if free_qty is None or locked_qty is None:
                raise ValueError(f"invalid non-finite or negative balance: {balance!r}")
            total_qty = free_qty + locked_qty
            asset_name = clean_scalar_str(balance.get("asset")) or ""
            if not asset_name:
                continue
            if total_qty <= 0:
                if asset_name in sym.symbols:
                    print(f"get_account_assets_balances: Skip {asset_name} because total_qty is 0")
                    continue
            result.append(
                {
                    "asset": asset_name,
                    "free": free_qty,
                    "locked": locked_qty,
                    "total": total_qty,
                }
            )
        return result
    except Exception as e:
        print(f"get_account_assets_balances: Error reading balances: {e}")
        if raise_errors:
            raise
        return []




def _validate_side(order_type, symbol) -> str:
    order_type = _normalize_side(order_type)
    sym.validate_params(order_type, symbol)
    return order_type


def get_open_orders(order_type, symbol, *, strict=False, allowed_owners=None):
    strict = _parse_bool_flag(strict, False)
    order_type = _validate_side(order_type, symbol)
    symbol = clean_upper_scalar(symbol) or ""
        
    try:
        open_orders = client.get_open_orders(symbol=symbol)
        return filter_and_normalize_open_orders(
            open_orders,
            order_type.upper(),
            allowed_owners=allowed_owners,
            rc_mod=rc,
            owner_map_fn=ProviderSsotBridgeMixin.get_accepted_retry_order_owner_map,
            fallback_extract_oid=True,
        )
    except Exception as e:
        print(f"Error getting open {order_type} orders: {e}")
        if strict:
            raise
        return {}


def _cancel_and_resolve(symbol, order_id) -> bool:
    if cancel_order(symbol, order_id):
        try:
            ProviderSsotBridgeMixin.resolve_accepted_retry_order(symbol, order_id, provider_name="binance")
        except Exception:
            pass
        return True
    return False


_LAST_CANCEL_ERROR = threading.local()


def get_last_cancel_error():
    """Return the last exception raised during ``cancel_order`` on this thread, or ``None``."""
    return getattr(_LAST_CANCEL_ERROR, "error", None)


def cancel_order(symbol, order_id):
    """Cancel one order; return the venue cancel payload (it carries ``origQty``/``executedQty``), else True; False on failure."""
    _LAST_CANCEL_ERROR.error = None
    try:
        if (symbol := clean_upper_scalar(symbol)) is None:
            return False
        oid_arg = normalize_scalar_order_id(order_id)
        if oid_arg is None:
            return False
        res = client.cancel_order(symbol=symbol, orderId=oid_arg)
        print(f"The order with ID {order_id} was cancelled.")
        return res if isinstance(res, dict) and res else True
    except Exception as e:
        _LAST_CANCEL_ERROR.error = e
        print(f"Error canceling order {order_id}: {e}")
        return False


def reduce_order(symbol, order_id, qty, client_order_id):
    """Reduce the total quantity of a resting order to ``qty`` (Order Amend Keep Priority): it keeps its id, its client
    id and its place in the queue. The venue's refusal propagates; the order is then unchanged."""
    return client._put("order/amend/keepPriority", True, data={
        "symbol": symbol, "orderId": order_id, "newClientOrderId": client_order_id, "newQty": format_fixed_decimal(qty),
    })


def cancel_open_orders(order_type, symbol, allowed_owners=None):
    order_type = _validate_side(order_type, symbol)
    try:
        open_orders = get_open_orders(order_type, symbol, allowed_owners=allowed_owners)
        for order_id in open_orders:
            print(f"Cancelling order {order_id} for {symbol}")
            _cancel_and_resolve(symbol, order_id)
    except Exception as e:
        print(f"Error cancelling orders for {symbol}: {e}")


def cancel_expired_orders(order_type, symbol, expire_time, allowed_owners=None):
    order_type = _validate_side(order_type, symbol)
    if (expire_val := safe_pos_float(expire_time, default=None)) is None:
        return
    if not (open_orders := get_open_orders(order_type, symbol, allowed_owners=allowed_owners)):
        return
    current_time = time.time()
    print(f"Available open orders {len(open_orders)}. Try cancel {order_type} orders type ... ")
    count = 0
    for order_id in iter_expired_open_order_ids(open_orders, expire_val, current_time_sec=current_time):
        if _cancel_and_resolve(symbol, order_id):
            print(f"Cancelled {order_type} order with ID: {order_id} due to expiration.")
            count += 1
        else:
            print("Needs cancel because expiration!")
    print(f"Cancelled {count} orders")


# ---------------- Portfolio value query API ----------------

ASSET_VALUE_CACHE_TTL_SECONDS = 120

_asset_value_cache = {"value": None, "timestamp": 0.0}
_asset_value_cache_lock = threading.Lock()


def _get_symbol_price_safe(symbol, *, raise_errors=False):
    try:
        sym_u = clean_upper_scalar(symbol)
        if sym_u is None:
            return None
        ticker = client.get_symbol_ticker(symbol=sym_u)
        if not isinstance(ticker, dict):
            return None
        if "symbol" in ticker and clean_upper_scalar(ticker.get("symbol")) != sym_u:
            return None
        raw_px = ticker.get("price")
        return safe_pos_float(raw_px, default=None)
    except Exception as exc:
        if _parse_bool_flag(raise_errors, False) and getattr(exc, "code", None) != -1121:
            raise
        return None


def _convert_to_usdc(asset, amount, *, raise_errors=False):
    if (asset_clean := clean_upper_scalar(asset)) is None:
        return 0.0
    amt_f = safe_pos_float(amount, default=0.0)
    if amt_f <= 0:
        return 0.0
    if asset_clean in {"USDC", "USD"}:
        return amt_f

    sym_direct = ensure_quote_suffix(asset_clean, "USDC")
    price = _get_symbol_price_safe(sym_direct, raise_errors=True) if raise_errors else _get_symbol_price_safe(sym_direct)
    if price:
        return amt_f * price

    sym_inv = f"USDC{asset_clean}"
    inv_price = _get_symbol_price_safe(sym_inv, raise_errors=True) if raise_errors else _get_symbol_price_safe(sym_inv)
    if inv_price and inv_price > 0:
        return amt_f / inv_price

    if asset_clean in {"USDT", "FDUSD"}:
        return amt_f

    return 0.0


def get_total_assets_value_usdc(use_cache=True, cache_ttl_seconds=ASSET_VALUE_CACHE_TTL_SECONDS, raise_errors=False):
    use_cache = _parse_bool_flag(use_cache, True)
    raise_errors = _parse_bool_flag(raise_errors, False)
    now = time.time()
    ttl_f = safe_nonneg_float(
        cache_ttl_seconds,
        default=safe_nonneg_float(ASSET_VALUE_CACHE_TTL_SECONDS, default=0.0),
    )
    if use_cache:
        with _asset_value_cache_lock:
            if (
                _asset_value_cache["value"] is not None
                and 0 <= (now - _asset_value_cache["timestamp"]) < ttl_f
            ):
                return _asset_value_cache["value"]

    total_value = 0.0
    try:
        for balance in get_account_assets_balances(raise_errors=True):
            total_value += _convert_to_usdc(balance["asset"], balance["total"], raise_errors=True)
    except Exception as e:
        print("Error: get_total_assets_value_usdc: Error calculating portfolio value:", e)
        if raise_errors:
            raise
        return None

    with _asset_value_cache_lock:
        if total_value > 0:
            _asset_value_cache["value"] = total_value
            _asset_value_cache["timestamp"] = now
        else:
            print("Error: get_total_assets_value_usdc: Total value can't be calculated")
            return None

    return _asset_value_cache["value"]
