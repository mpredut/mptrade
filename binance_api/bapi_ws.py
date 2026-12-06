"""
Binance WebSocket - shared infrastructure and two streams
=========================================================

AsyncReconnectStreamBase
    Shared thread and asyncio loop, reconnect backoff, clean shutdown, and
    interruptible sleep. Subclasses implement only ``_connect_and_run``.

BinancePriceStream       (public, market data)
    Combined stream: one socket, one thread, N ticker symbols, dynamic subscriptions.
    Historical alias: ``BinanceWebSocketManager``.
    URL: wss://stream.binance.com:9443/stream?streams=btcusdt@ticker/...

BinanceAccountStream     (private user-data execution reports)
    WS-API with Ed25519 ``session.logon`` and keepalive. Events are delivered through
    callbacks, avoiding a dependency on ``cacheManager`` and its import cycle.
"""

import asyncio
import logging
import math
import threading
import time
import websockets

from typing import Optional, Callable

import instrument_registry as sym
from botcore import (
    _load_ed25519_signing_key,
    _parse_bool_flag,
    _sign_ed25519,
    clamp_price_to_bbo_mid,
    safe_float,
    safe_int,
    safe_pos_float,
    safe_nonneg_float,
    safe_nonneg_int,
)
from . import bapi_client
from providers.ws_stream import (
    AsyncReconnectStreamBase,
    PublicPriceStreamBase,
    WS_CLOSE_TIMEOUT,
    WS_PING_INTERVAL,
    WS_PING_TIMEOUT,
    WS_RECV_TIMEOUT,
    WS_STOP_TIMEOUT,
)
from state_io import JSONDecodeError, encode_json_payload, parse_json_payload

import credentials as _credentials

api_key_ws = _credentials.api_key_ws

logger = logging.getLogger("binance.ws")

# --- Constants ---------------------------------------------------------------

WS_BASE_URL      = "wss://stream.binance.com:9443/stream"   # market data
WS_API_URL       = "wss://ws-api.binance.com:443/ws-api/v3"  # user-data (auth)
WS_MAX_STREAMS   = 1024        # Binance limit per connection
WS_USERDATA_RECV_TIMEOUT = 30.0
WS_USERDATA_KEEPALIVE_SEC = 30 * 60
WS_USERDATA_LOSS_TIMEOUT_SEC = 40


class _Cmd:
    SUBSCRIBE   = "SUBSCRIBE"
    UNSUBSCRIBE = "UNSUBSCRIBE"


class BinancePriceStream(PublicPriceStreamBase):
    """
    Public market-data stream: live prices through one Combined Stream thread,
    one WebSocket, and N multiplexed symbols. Symmetric with BinanceAccountStream.

    Public API:
        start()/stop(), add_symbol(s)/remove_symbol(s), get_price(s),
        get_all_prices(), subscribe(sub)/unsubscribe(sub), running_symbols.
    """

    _VENUE_NAME = "binance"
    _MAX_STREAMS = WS_MAX_STREAMS

    def __init__(self, symbols: Optional[list] = None, *, stale_reconnect_sec: float = 120.0):
        super().__init__(symbols=symbols, stale_reconnect_sec=stale_reconnect_sec)
        self._cmd_queue: Optional[asyncio.Queue] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._req_id = 0

    def start(self, name: str = "BinanceWS", daemon: bool = False) -> "BinancePriceStream":
        # Preserve the original non-daemon market-manager thread behavior.
        super().start(name=name, daemon=_parse_bool_flag(daemon, default=False))
        return self

    # --- Async core ----------------------------------------------------------
    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._cmd_queue = asyncio.Queue()   # Create it in the event loop that uses it.
        try:
            await self._run_with_reconnect(self._connect_and_run)
        finally:
            self._cmd_queue = None
            self._loop = None

    async def _connect_and_run(self) -> None:
        # Wait for symbols here rather than treating the wait as a session. This avoids
        # increasing backoff before a real connection session occurs.
        while not self._stop_event.is_set():
            with self._lock:
                current_symbols = set(self._subscribed)
            if current_symbols:
                break
            await self._interruptible_sleep(1.0)
        if self._stop_event.is_set() or not current_symbols:
            return
        # Drain commands queued before this reconnect because ``current_symbols``
        # already reflects the latest ``_subscribed`` set used in the URL below.
        if self._cmd_queue is not None:
            while not self._cmd_queue.empty():
                try:
                    self._cmd_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
        streams = "/".join(f"{s.lower()}@ticker" for s in sorted(current_symbols))
        url = f"{WS_BASE_URL}?streams={streams}"
        logger.info("Connecting to combined stream (%d symbols)...", len(current_symbols))
        async with websockets.connect(
            url, ping_interval=WS_PING_INTERVAL, ping_timeout=WS_PING_TIMEOUT,
            close_timeout=WS_CLOSE_TIMEOUT,
        ) as ws:
            logger.info("Connected. Streams active: %d", len(current_symbols))
            await self._session(ws)             # ``_run_with_reconnect`` manages backoff.

    async def _session(self, ws) -> None:
        """Run receive and command loops concurrently within one session.

        When either task terminates, cancel both so ``_connect_and_run`` reconnects.
        """
        recv_task = asyncio.create_task(self._recv_loop(ws))
        cmd_task  = asyncio.create_task(self._cmd_loop(ws))
        done = set()
        try:
            done, _ = await asyncio.wait(
                [recv_task, cmd_task], return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (recv_task, cmd_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(recv_task, cmd_task, return_exceptions=True)
        for task in done:
            if not task.cancelled():
                exc = task.exception()
                if exc and not self._stop_event.is_set():
                    logger.warning("Session task ended with: %s", exc)

    async def _recv_loop(self, ws) -> None:
        session_start = time.monotonic()
        while not self._stop_event.is_set():
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=WS_RECV_TIMEOUT)
            except asyncio.TimeoutError:
                raw = None
            except websockets.exceptions.ConnectionClosed:
                logger.info("Connection closed by server, reconnecting...")
                break
            if raw is not None:
                try:
                    self._process_message(raw)
                except JSONDecodeError as e:
                    logger.warning("JSON decode error: %s", e)
            if self._check_data_staleness_or_reconnect(session_start, stream_logger=logger):
                break

    async def _cmd_loop(self, ws) -> None:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        if self._cmd_queue is None:
            self._cmd_queue = asyncio.Queue()
        while not self._stop_event.is_set():
            try:
                cmd = await asyncio.wait_for(self._cmd_queue.get(), timeout=WS_RECV_TIMEOUT)
            except asyncio.TimeoutError:
                continue
            self._req_id += 1
            payload = encode_json_payload({
                "method": cmd["method"], "params": [cmd["stream"]], "id": self._req_id})
            try:
                await ws.send(payload)
                logger.debug("%s: %s", cmd["method"], cmd["stream"])
            except websockets.exceptions.ConnectionClosed:
                logger.info("Connection lost while sending %s for %s", cmd["method"], cmd["stream"])
                break
            except Exception as e:
                logger.error("Failed to send %s: %s", cmd["method"], e)

    def _process_message(self, raw: str) -> None:
        """{"stream": "btcusdc@ticker", "data": {"s": "BTCUSDC", "c": "65432.10", ...}}"""
        try:
            envelope = parse_json_payload(raw)
            if not isinstance(envelope, dict):
                raise TypeError("WS envelope must be a dict")
            if "result" in envelope:                    # subscribe/unsubscribe acknowledgment
                logger.debug("WS ack: %s", envelope)
                return
            data   = envelope.get("data", envelope)
            if not isinstance(data, dict):
                raise TypeError("WS ticker data must be a dict")
            symbol = data["s"]
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError(f"invalid ticker symbol: {symbol!r}")
            symbol = symbol.strip().upper()
            raw_stream = envelope.get("stream")
            if isinstance(raw_stream, str) and "@" in raw_stream:
                stream_sym = raw_stream.split("@", 1)[0].strip().upper()
                if stream_sym and stream_sym != symbol:
                    raise ValueError(
                        f"WS stream/symbol mismatch: stream={raw_stream!r} data.s={symbol!r}"
                    )
            price = safe_pos_float(data["c"], default=None)
            if price is None:
                raise ValueError(f"invalid ticker price: {data['c']!r}")
            raw_b = data.get("b")
            raw_a = data.get("a")
            price = clamp_price_to_bbo_mid(price, raw_b, raw_a)
            if price is None:
                raise ValueError(f"invalid ticker price: {data['c']!r}")
            raw_ts = (
                data.get("E")
                if not isinstance(data.get("E"), bool) and data.get("E") is not None
                else data.get("C")
            )
            ts_ms = self._normalize_tick_timestamp_ms(raw_ts, strict_invalid=True)
            with self._lock:
                self._prices[symbol] = price
            self._notify_subscribers(symbol, [[ts_ms, price]])
        except (KeyError, ValueError, TypeError, OverflowError, JSONDecodeError) as e:
            logger.warning("process_message error: %s | raw: %s", e, str(raw)[:120])

    # --- Enqueue command (thread-safe) ---------------------------------------
    def _enqueue_cmd(self, method: str, symbol: str) -> None:
        if self._cmd_queue is None:
            logger.warning("Manager not started, cannot send %s for %s", method, symbol)
            return
        item = {"method": method, "stream": f"{symbol.lower()}@ticker"}
        loop = getattr(self, "_loop", None) or getattr(self._cmd_queue, "_loop", None)
        if loop is not None and loop.is_running():
            try:
                if asyncio.get_running_loop() is loop:
                    self._cmd_queue.put_nowait(item)
                    return
            except RuntimeError:
                pass
            try:
                loop.call_soon_threadsafe(self._cmd_queue.put_nowait, item)
                return
            except RuntimeError:
                pass
        self._cmd_queue.put_nowait(item)

    # --- Public API ----------------------------------------------------------
    def add_symbol(self, symbol: str) -> bool:
        if not super().add_symbol(symbol):
            return False
        norm_s = self._norm_ws_symbol(symbol)
        if norm_s:
            self._enqueue_cmd(_Cmd.SUBSCRIBE, norm_s)
        return True

    def remove_symbol(self, symbol: str) -> bool:
        if not super().remove_symbol(symbol):
            logger.debug("[%s] Not subscribed", symbol)
            return False
        norm_s = self._norm_ws_symbol(symbol)
        if norm_s:
            self._enqueue_cmd(_Cmd.UNSUBSCRIBE, norm_s)
        return True


# ==============================================================================
#  User data - private WS-API session.logon and execution reports
# ==============================================================================

class BinanceAccountStream(AsyncReconnectStreamBase):
    """
    Authenticated user-data stream. Events are delivered through callbacks so the
    stream does not depend on ``cacheManager`` or create an import cycle:
        on_event(payload)      - real event (executionReport, etc.)
        on_available(bool)     - WebSocket available (key and library present)
        on_healthy()           - a live signal (event/ping) was received
        on_unhealthy()         - lost connection or expired watchdog
    """

    def __init__(self, on_event: Callable,
                 on_available: Optional[Callable] = None,
                 on_healthy: Optional[Callable] = None,
                 on_unhealthy: Optional[Callable] = None,
                 keepalive_sec: float = WS_USERDATA_KEEPALIVE_SEC,
                 loss_timeout_sec: float = WS_USERDATA_LOSS_TIMEOUT_SEC):
        super().__init__()
        self.on_event = on_event
        self.on_available = on_available or (lambda *_: None)
        self.on_healthy = on_healthy or (lambda: None)
        self.on_unhealthy = on_unhealthy or (lambda: None)
        self.keepalive_sec = safe_pos_float(keepalive_sec, default=safe_pos_float(WS_USERDATA_KEEPALIVE_SEC, 0.0))
        self.loss_timeout_sec = safe_pos_float(loss_timeout_sec, default=safe_pos_float(WS_USERDATA_LOSS_TIMEOUT_SEC, 0.0))
        self._signing_key = _load_ed25519_signing_key()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._health_lock = threading.Lock()
        self._last_event_ts = 0.0
        self._last_event_mono = 0.0
        self._available = False
        self._healthy = False

    # Local health state and callback propagation.
    def _mark_available(self, value: bool) -> None:
        flag = _parse_bool_flag(value, default=False)
        with self._health_lock:
            self._available = flag
        self.on_available(flag)

    def _mark_event(self) -> None:
        with self._health_lock:
            self._last_event_ts = time.time()
            self._last_event_mono = time.monotonic()
            self._healthy = True
        self.on_healthy()

    def _mark_unhealthy(self) -> None:
        with self._health_lock:
            self._healthy = False
        self.on_unhealthy()

    def start(self, name: str = "WSUserData", daemon: bool = True) -> "BinanceAccountStream":
        super().start(name=name, daemon=_parse_bool_flag(daemon, default=True))
        with self._start_lock:
            if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
                self._watchdog_thread = threading.Thread(
                    target=self._watchdog_loop, name="WSUserDataWatchdog", daemon=True)
                self._watchdog_thread.start()
        return self

    def stop(self, timeout: float = WS_STOP_TIMEOUT) -> bool:
        eff_timeout = safe_nonneg_float(timeout, default=safe_nonneg_float(WS_STOP_TIMEOUT, 0.0))
        ok = super().stop(timeout=eff_timeout)          # Set stop event and join run thread.
        if (
            self._watchdog_thread
            and self._watchdog_thread.is_alive()
            and self._watchdog_thread is not threading.current_thread()
        ):
            self._watchdog_thread.join(timeout=eff_timeout)  # Stop the watchdog cleanly too.
        return ok

    # --- Signed logon (login + keepalive) ------------------------------------
    def _signed_logon_msg(self, msg_id: str) -> str:
        raw_offset = getattr(getattr(bapi_client, "_client", None), "timestamp_offset", 0)
        offset_ms = safe_int(raw_offset, default=0) or 0
        timestamp = math.trunc(time.time() * 1000) + offset_ms
        params_str = f"apiKey={api_key_ws}&timestamp={timestamp}"
        signature = _sign_ed25519(self._signing_key, params_str)
        return encode_json_payload({
            "id": msg_id, "method": "session.logon",
            "params": {"apiKey": api_key_ws, "timestamp": timestamp, "signature": signature}})

    @staticmethod
    def _maybe_resync_clock_on_1021(resp: object) -> None:
        if isinstance(resp, dict) and isinstance(err := resp.get("error"), dict):
            if safe_int(err.get("code"), default=None) == -1021:
                bapi_client.sync_time()

    @staticmethod
    def _classify(event: dict):
        """Return ``(kind, payload)`` for ping, command response, or unpacked event."""
        if not isinstance(event, dict):
            return "event", {}
        if "id" in event:
            return ("ping" if event.get("id") == "ping" else "response"), event
        if "event" in event:
            inner = event["event"]
            return "event", (inner if isinstance(inner, dict) else {})
        return "event", event

    async def _main(self) -> None:
        if self._signing_key is None or not api_key_ws:
            self._mark_available(False); self._mark_unhealthy()
            logger.error("[WS] The Ed25519/API key is missing -> falling back to polling.")
            return
        self._mark_available(True)
        await self._run_with_reconnect(self._connect_and_run)

    async def _connect_and_run(self) -> None:
        async with websockets.connect(
            WS_API_URL,
            ping_interval=WS_PING_INTERVAL,
            ping_timeout=WS_PING_TIMEOUT,
            close_timeout=WS_CLOSE_TIMEOUT,
        ) as ws:
            # Login
            await ws.send(self._signed_logon_msg("login"))
            resp = parse_json_payload(await asyncio.wait_for(ws.recv(), timeout=10))
            if not isinstance(resp, dict) or resp.get("status") != 200:
                self._maybe_resync_clock_on_1021(resp)
                raise RuntimeError(f"login failed: {resp}")     # The base reconnect loop applies backoff.
            logger.info("[WS] Login OK")
            # Do not reset backoff here. The reconnect loop does so only after a stable
            # session, protecting the connection rate limit from reconnect storms.

            await ws.send(encode_json_payload({"id": "sub", "method": "userDataStream.subscribe"}))
            self._mark_event()
            last_keepalive = last_ping = time.monotonic()

            while not self._stop_event.is_set():
                now_mono = time.monotonic()
                with self._health_lock:
                    last_ev_mono = self._last_event_mono
                if last_ev_mono > 0.0 and (now_mono - last_ev_mono) > self.loss_timeout_sec:
                    self._mark_unhealthy()
                    raise RuntimeError(
                        f"account stream silent for {now_mono - last_ev_mono:.1f}s (> {self.loss_timeout_sec:.1f}s)"
                    )
                if now_mono - last_keepalive >= self.keepalive_sec:
                    # Query session.status rather than re-sending session.logon, which replaces
                    # the authenticated session and triggers eventStreamTerminated on Binance WS-API v3.
                    await ws.send(encode_json_payload({"id": "keepalive", "method": "session.status"}))
                    last_keepalive = now_mono
                ping_interval = max(1.0, self.loss_timeout_sec / 2.0)
                if now_mono - last_ping >= ping_interval:
                    await ws.send(encode_json_payload({"id": "ping", "method": "ping"}))
                    last_ping = now_mono

                recv_timeout = min(
                    safe_pos_float(WS_USERDATA_RECV_TIMEOUT, 0.0) or 0.0,
                    max(1.0, ping_interval - max(0.0, time.monotonic() - last_ping)),
                )
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
                except asyncio.TimeoutError:
                    logger.debug("[WS] Heartbeat (no events)")
                    continue

                try:
                    event = parse_json_payload(raw)
                except (TypeError, ValueError, JSONDecodeError) as e:
                    logger.warning(f"[WS] Invalid JSON on account stream: {e}")
                    continue
                if not isinstance(event, dict):
                    logger.warning("[WS] Ignoring non-object account frame: %r", event)
                    continue
                logger.debug("[WS RAW] %s", str(raw)[:200])
                kind, payload = self._classify(event)
                if kind == "ping":
                    if event.get("status") in (None, 200):
                        self._mark_event()
                    else:
                        logger.warning("[WS] Non-200 ping response on account stream: %s", event)
                    continue
                if kind == "response":
                    if event.get("status") not in (None, 200):
                        logger.warning("[WS] Error response id=%s status=%s: %s",
                                       event.get("id"), event.get("status"), event)
                        if event.get("id") in ("sub", "keepalive"):
                            if event.get("id") == "keepalive":
                                self._maybe_resync_clock_on_1021(event)
                            raise RuntimeError(f"{event.get('id')} failed: {event}")
                    elif (
                        event.get("id") == "keepalive"
                        and isinstance(res := event.get("result"), dict)
                        and (("authorizedSince" in res and not res.get("authorizedSince")) or res.get("userDataStream") is False)
                    ):
                        raise RuntimeError(f"keepalive session inactive: {event}")
                    else:
                        self._mark_event()
                    continue
                if payload.get("e") == "eventStreamTerminated":
                    raise RuntimeError(f"Binance userDataStream terminated by server: {payload}")
                self._mark_event()
                self.on_event(payload)

    def _on_session_end(self, exc: Optional[Exception]) -> None:
        # Mark every failed session unhealthy so polling becomes the fallback.
        if exc is not None:
            self._mark_unhealthy()

    def _watchdog_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.time()
            now_mono = time.monotonic()
            with self._health_lock:
                if not self._last_event_ts:
                    age = math.inf
                elif self._last_event_mono > 0.0:
                    age = max(0.0, now_mono - self._last_event_mono)
                else:
                    raw_age = now - self._last_event_ts
                    age = math.inf if raw_age < -60.0 else max(0.0, raw_age)
                available, healthy = self._available, self._healthy
            if available and healthy and age > self.loss_timeout_sec:
                age_i = safe_nonneg_int(age, default=None)
                age_s = str(age_i) if age_i is not None else "inf"
                logger.warning("[WS][WARN] No WS events for %ss -> falling back to polling.", age_s)
                self._mark_unhealthy()
            self._stop_event.wait(5)


# --- Market data entry point (shared singleton, LAZY start) ------------------

bapi_ws_manager = BinancePriceStream(symbols=sym.symbols)   # Importing does not open a socket.


def get_ws_manager() -> BinancePriceStream:
    """Return the market-data stream, starting it lazily on the first request."""
    if not bapi_ws_manager.is_running:
        bapi_ws_manager.start()
    return bapi_ws_manager


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(threadName)s] %(levelname)s: %(message)s")
    manager = get_ws_manager()
    try:
        while True:
            time.sleep(5)
            prices = manager.get_all_prices()
            print(f"Prices received: {len(prices)} / {len(manager.running_symbols)}")
            for symbol, price in list(prices.items())[:3]:
                print(f"  {symbol}: {price:.4f}")
    except KeyboardInterrupt:
        print("Shutting down...")
        manager.stop()
