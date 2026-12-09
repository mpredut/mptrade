"""Regression tests for Cycle #3 bug hunt across caches, core infra, providers, execution, guards, and intelligence."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Group 1: Cache Producers, Account/Price Caches, Core Infra, State Stores
# ---------------------------------------------------------------------------


def test_cache_interface_generation_lock_order_matches_bounded_archive(tmp_path):
    """CacheManagerInterface persistence acquires _generation_lock outside self.lock (no AB-BA deadlock)."""
    from cacheprice import Cache365PriceManager

    fn = str(tmp_path / "cache_365_price_BTCUSDC.jsonl")
    mgr = Cache365PriceManager(60, ["BTCUSDC"], fn, data_sync_mode="producer")
    now_ms = int(time.time() * 1000)
    mgr.cache["BTCUSDC"] = [[now_ms - 2000, 60000.0], [now_ms - 1000, 60100.0]]

    events: list[str] = []
    orig_gen_lock = mgr._generation_lock
    orig_lock = mgr.lock

    class _TrackedLock:
        def __enter__(self):
            events.append("self.lock")
            return orig_lock.__enter__()

        def __exit__(self, *a):
            return orig_lock.__exit__(*a)

    class _TrackedGenCM:
        def __init__(self, cm):
            self._cm = cm

        def __enter__(self):
            events.append("gen_lock")
            return self._cm.__enter__()

        def __exit__(self, *a):
            return self._cm.__exit__(*a)

    mgr.lock = _TrackedLock()
    mgr._generation_lock = lambda: _TrackedGenCM(orig_gen_lock())

    assert mgr._save_state_to_file_impl() is True
    assert events.index("gen_lock") < events.index("self.lock")

    events.clear()
    assert mgr.compact_jsonl() is True
    assert events.index("gen_lock") < events.index("self.lock")


def test_state_stores_resolve_flat_paths_and_preserve_empty_cached_dict(tmp_path):
    """Flat cachedb/<file> paths resolve to canonical subdomain paths during RMW without wiping sibling data."""
    from cachepaths import (
        LLM_QUOTA_STATUS_FILENAME,
        MICROSTRUCTURE_CYCLE_HISTORY_FILENAME,
        ORDER_RETRY_QUARANTINE_ALERTS_FILENAME,
        PORTFOLIO_POSITIONS_STATE_FILENAME,
        VENUE_BALANCES_STATE_FILENAME,
        resolve_cachedb_filepath,
    )
    from state_stores.llm_quota_status import LlmQuotaStatusStore
    from state_stores.microstructure_cycle_history import MicrostructureCycleHistoryStore
    from state_stores.order_retry_quarantine_alerts import OrderRetryQuarantineAlertsStore
    from state_stores.portfolio_positions_state import PortfolioPositionsStateStore
    from state_stores.venue_balances_state import VenueBalancesStateStore

    cdir = tmp_path / "cachedb"
    cdir.mkdir(parents=True, exist_ok=True)
    for sub in ("portfolio", "orders", "bots", "llm", "state"):
        (tmp_path / "statedb" / sub).mkdir(parents=True, exist_ok=True)
    now_s = time.time()

    # 1. VenueBalancesStateStore: seed canonical statedb/portfolio file, upsert via flat cachedb/ path -> sibling preserved
    flat_vb = str(cdir / VENUE_BALANCES_STATE_FILENAME)
    resolved_vb = VenueBalancesStateStore.resolve_path(str(cdir))
    os.makedirs(os.path.dirname(resolved_vb), exist_ok=True)
    with open(resolved_vb, "w", encoding="utf-8") as fh:
        json.dump({"cash:binance:USDC": {"venue": "binance", "asset": "USDC", "free": 1000.0, "ts": now_s}}, fh)
    assert VenueBalancesStateStore.upsert_locked(
        flat_vb, {"cash:kraken:USD": {"venue": "kraken", "asset": "USD", "free": 500.0, "ts": now_s}}
    )
    vb_after = json.loads(open(resolved_vb, encoding="utf-8").read())
    assert "cash:binance:USDC" in vb_after and "cash:kraken:USD" in vb_after

    # 2. PortfolioPositionsStateStore: same protection
    flat_pp = str(cdir / PORTFOLIO_POSITIONS_STATE_FILENAME)
    resolved_pp = PortfolioPositionsStateStore.resolve_path(str(cdir))
    os.makedirs(os.path.dirname(resolved_pp), exist_ok=True)
    with open(resolved_pp, "w", encoding="utf-8") as fh:
        json.dump({"pos:binance:BTCUSDC": {"venue": "binance", "symbol": "BTCUSDC", "free_base": 0.1, "ts": now_s}}, fh)
    assert PortfolioPositionsStateStore.upsert_locked(
        flat_pp, {"pos:kraken:HYPEUSD": {"venue": "kraken", "symbol": "HYPEUSD", "free_base": 5.0, "ts": now_s}}
    )
    pp_after = json.loads(open(resolved_pp, encoding="utf-8").read())
    assert "pos:binance:BTCUSDC" in pp_after and "pos:kraken:HYPEUSD" in pp_after

    # 3. MicrostructureCycleHistoryStore, OrderRetryQuarantineAlertsStore, LlmQuotaStatusStore
    flat_mh = str(cdir / MICROSTRUCTURE_CYCLE_HISTORY_FILENAME)
    resolved_mh = MicrostructureCycleHistoryStore.resolve_path(str(cdir))
    os.makedirs(os.path.dirname(resolved_mh), exist_ok=True)
    with open(resolved_mh, "w", encoding="utf-8") as fh:
        json.dump({"BTCUSDC": [{"ts": now_s, "px": 60000.0}]}, fh)
    assert "BTCUSDC" in MicrostructureCycleHistoryStore.load_path(flat_mh)

    flat_qa = str(cdir / ORDER_RETRY_QUARANTINE_ALERTS_FILENAME)
    resolved_qa = OrderRetryQuarantineAlertsStore.resolve_path(str(cdir))
    os.makedirs(os.path.dirname(resolved_qa), exist_ok=True)
    with open(resolved_qa, "w", encoding="utf-8") as fh:
        json.dump({"k1": [["a"]], "k2": [["b"]]}, fh)
    assert OrderRetryQuarantineAlertsStore.clear_key_locked(flat_qa, "k1") is True
    assert "k1" not in json.loads(open(resolved_qa, encoding="utf-8").read())

    flat_lq = str(cdir / LLM_QUOTA_STATUS_FILENAME)
    resolved_lq = LlmQuotaStatusStore.resolve_path(str(cdir))
    os.makedirs(os.path.dirname(resolved_lq), exist_ok=True)
    with open(resolved_lq, "w", encoding="utf-8") as fh:
        json.dump({"available_credits": 12.5}, fh)
    assert LlmQuotaStatusStore.read_recovering_path(flat_lq)["available_credits"] == 12.5

    # 4. Empty canonical {} file with use_cache=True must NOT fall through to stale legacy cachedb/state/ file
    with open(resolved_vb, "w", encoding="utf-8") as fh:
        json.dump({}, fh)
    legacy_vb = cdir / "state" / VENUE_BALANCES_STATE_FILENAME
    legacy_vb.parent.mkdir(parents=True, exist_ok=True)
    legacy_vb.write_text(json.dumps({"cash:stale:USD": {"free": 9999.0}}), encoding="utf-8")
    assert VenueBalancesStateStore.read_dict(str(cdir), use_cache=True) == {}


def test_cache_order_filled_partial_overlapping_batch_preserves_earlier_fills(tmp_path):
    """Overlapping incremental batch [F2, F3] into existing [F1, F2] without _fills must preserve F1 qty."""
    from cacheaccount import CacheOrderFilledManager

    cache_file = str(tmp_path / "cache_order_filled_kraken.json")
    now_ms = 1_795_500_000_000
    # Seed legacy/prior row with F1 (1.0 @ 100) + F2 (1.0 @ 100) -> qty 2.0, no _fills dict
    with open(cache_file, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "items": {
                    "HYPEUSD": [
                        {
                            "orderId": "ORD-1",
                            "symbol": "HYPEUSD",
                            "side": "BUY",
                            "price": 100.0,
                            "quantity": 2.0,
                            "timestamp": now_ms,
                            "_fillIds": ["F1", "F2"],
                        }
                    ]
                },
                "fetchtime": {"HYPEUSD": now_ms},
            },
            fh,
        )
    # Overlapping incremental batch contains F2 (1.0 @ 100) + unseen F3 (1.5 @ 110)
    CacheOrderFilledManager.merge_venue_filled_orders_snapshot(
        cache_file,
        {
            "HYPEUSD": [
                {"id": "F2", "orderId": "ORD-1", "side": "BUY", "price": 100.0, "qty": 1.0, "timestamp": now_ms},
                {"id": "F3", "orderId": "ORD-1", "side": "BUY", "price": 110.0, "qty": 1.5, "timestamp": now_ms + 1000},
            ]
        },
        venue="kraken",
        now_ms=now_ms + 2000,
        is_snapshot=False,
    )
    out = json.loads(open(cache_file, encoding="utf-8").read())
    row = out["items"]["HYPEUSD"][0]
    # Total qty MUST be 2.0 (F1+F2) + 1.5 (unseen F3) = 3.5, NOT overwritten to 2.5!
    assert row["quantity"] == pytest.approx(3.5, abs=1e-6)
    assert set(row["_fillIds"]) == {"F1", "F2", "F3"}


def test_kraken_ws_loop_backs_off_on_periodic_rest_sync_failure(tmp_path, monkeypatch):
    """Failed periodic REST Ledgers sync must back off rather than firing every 15s keepalive."""
    import cacheaccount as ca

    calls = []
    now_box = [1_795_500_000_000]
    stop_ev = threading.Event()

    class _FakeWS:
        def __init__(self, url, on_open=None, on_message=None, on_error=None, on_close=None):
            self.on_open = on_open
            self.on_message = on_message

        def run_forever(self, **_kw):
            self.on_open(self)
            # Keepalive 1 at +310s -> triggers REST sync (which raises rate limit)
            now_box[0] += 310_000
            self.on_message(self, '{"event":"heartbeat"}')
            time.sleep(0.05)
            # Keepalive 2 only +16s later -> must be suppressed by 30s+ backoff!
            now_box[0] += 16_000
            self.on_message(self, '{"event":"heartbeat"}')
            time.sleep(0.05)
            stop_ev.set()

    def _fake_fetch(*_a, **_kw):
        calls.append(now_box[0])
        if len(calls) == 1:
            return {"HYPEUSD": []}  # seed succeeds
        raise RuntimeError("EAPI:Rate limit exceeded")

    fake_prov = SimpleNamespace(
        PRIVATE_WS_URL="wss://ws-auth.kraken.com/",
        fetch_ledger_fills_by_symbol=_fake_fetch,
        build_ws_own_trades_subscription=lambda _c: "{}",
        extract_ws_own_trades=lambda _d, pairs=None: None,
        classify_ws_control_event=lambda _d: ("keepalive", None),
    )
    fake_ws_mod = SimpleNamespace(WebSocketApp=_FakeWS)
    monkeypatch.setitem(sys.modules, "websocket", fake_ws_mod)
    monkeypatch.setattr(ca, "resolve_now_ms", lambda _v=None: now_box[0])
    monkeypatch.setattr(ca, "_record_venue_health_sync", lambda *_a, **_kw: None)
    monkeypatch.setattr("providers.kraken_provider.KrakenProvider", fake_prov)

    ca.run_kraken_trade_ws_loop(
        SimpleNamespace(),
        cache_file=str(tmp_path / "cache_trade_kraken.json"),
        pairs=["HYPEUSD"],
        poll_interval=30.0,
        backoff_init=5.0,
        backoff_max=60.0,
        lookback_sec=3600.0,
        stop_event=stop_ev,
    )
    # Exactly 2 calls: 1 initial seed + 1 failed periodic sync (2nd keepalive +16s later skipped due to backoff)
    assert len(calls) == 2


def test_alertnotifiers_get_notification_server_registers_canonical_module(monkeypatch):
    """_get_notification_dispatcher must register sys.modules['notify_engine.ntfydispatcher'] cleanly."""
    from notify_engine import ntfyapi as an

    prev_mod = sys.modules.pop("notify_engine.ntfydispatcher", None)
    prev_cls = an._NOTIFICATION_DISPATCHER_CLS
    try:
        an._NOTIFICATION_DISPATCHER_CLS = None
        srv = an._get_notification_dispatcher()
        assert srv is not None
        assert "notify_engine.ntfydispatcher" in sys.modules
        assert type(srv).__name__ == "NtfyDispatcher"
    finally:
        an._NOTIFICATION_DISPATCHER_CLS = prev_cls
        if prev_mod is not None:
            sys.modules["notify_engine.ntfydispatcher"] = prev_mod


def test_new_coins_monitor_atomic_refresh_and_is_trade_enabled_throttle(tmp_path, monkeypatch):
    """NewCoinsMonitor refreshes atomically under lock; is_trade_enabled advances _CONFIG_LAST_CHECK on unchanged mtime."""
    from core import config as cfg
    from market_monitor.newcoinsdiscovery import NewCoinsMonitor

    fake_factory = SimpleNamespace(
        refresh_all=lambda: None,
        get_all_new_coins=lambda _d: {"cmc": [{"symbol": "NEWX", "name": "NewX", "slug": "newx"}]},
        get_available_sources=lambda: ["cmc"],
    )
    mon = NewCoinsMonitor(price_monitor=None, factory=fake_factory)
    assert "NEWX" in mon.all_symbols
    assert hasattr(mon, "_lock")

    # is_trade_enabled throttle check
    import botcore

    cfg_file = tmp_path / "config.env"
    cfg_file.write_text("TRADE_ENABLED=true\n", encoding="utf-8")
    txt_file = tmp_path / "config.txt"
    stat_calls = []
    orig_mtime = cfg._file_mtime

    def _counting_mtime(p):
        stat_calls.append(p)
        return orig_mtime(p)

    monkeypatch.setattr(cfg, "CONFIG_ENV_PATH", str(cfg_file))
    monkeypatch.setattr(cfg, "CONFIG_TXT_PATH", str(txt_file))
    monkeypatch.setattr(botcore, "CONFIG_ENV_PATH", str(cfg_file), raising=False)
    monkeypatch.setattr(botcore, "CONFIG_TXT_PATH", str(txt_file), raising=False)
    monkeypatch.setattr(cfg, "_file_mtime", _counting_mtime)
    monkeypatch.setattr(cfg, "_CONFIG_MTIME", (orig_mtime(str(cfg_file)), orig_mtime(str(txt_file))))
    monkeypatch.setattr(cfg, "_CONFIG_LAST_CHECK", 0.0)
    monkeypatch.setattr(cfg, "config_cache", {"trade_enabled": True})
    monkeypatch.setattr(botcore, "config_cache", {"trade_enabled": True}, raising=False)

    t_now = [1_795_500_100.0]
    monkeypatch.setattr(cfg._time, "time", lambda: t_now[0])
    assert cfg.is_trade_enabled() is True
    first_count = len(stat_calls)
    assert first_count == 2
    # 1 second later (within 5s throttle window): MUST NOT re-stat unchanged files
    t_now[0] += 1.0
    assert cfg.is_trade_enabled() is True
    assert len(stat_calls) == first_count


# ---------------------------------------------------------------------------
# Group 2: Venue Providers, Order Execution, Retry Queue, Valuation & Guards
# ---------------------------------------------------------------------------


def test_hyperliquid_submit_order_timeout_raises_provider_error_not_refused():
    """HyperliquidProvider.submit_order raises ProviderError on transport timeout, SubmissionRefused only on refusal."""
    from providers.hyperliquid_provider import HyperliquidProvider
    from providers.ohlc_utils import ProviderError
    from providers.strategy_executor import PairPrecision, SubmissionRefused

    prov = HyperliquidProvider(client=SimpleNamespace())
    prov.execution_enabled = lambda: True
    prov._pair = lambda: "HYPE/USDC"
    prov.validate_symbol = lambda _s: None
    prov._require_live_pair = lambda _s, _c: "HYPE/USDC"
    prov._resolve_order_price = lambda *_a, **_kw: 50.0
    prov._round_required_qty = lambda _s, q, _c: q
    prov.preflight_order = lambda *_a, **_kw: None

    # Timeout -> ProviderError (unknown outcome, preserves CLOID reconciliation)
    prov._execute_spot_order_live = lambda *_a, **_kw: (False, None, "ReadTimeout: timed out", None)
    with pytest.raises(ProviderError) as ei:
        prov.submit_order("HYPEUSDC", "BUY", 1.0, 50.0)
    assert not isinstance(ei.value, SubmissionRefused)

    # Definitive venue rejection -> SubmissionRefused
    prov._execute_spot_order_live = lambda *_a, **_kw: (False, None, "Order must have minimum value of $10", None)
    with pytest.raises(SubmissionRefused):
        prov.submit_order("HYPEUSDC", "BUY", 1.0, 50.0)


def test_kraken_balance_lookup_sums_spot_and_auto_earn_keys():
    """KrakenProvider sums spot + .F/.S keys even when spot key is 0.0."""
    from providers.kraken_provider import KrakenProvider

    bal_ex = {
        "ZUSD": {"balance": "0", "hold_trade": "0"},
        "ZUSD.F": {"balance": "808.83", "hold_trade": "800"},
        "USDC": {"balance": "0", "hold_trade": "0"},
        "USDC.F": {"balance": "2049.58", "hold_trade": "0"},
        "HYPE": {"balance": "0", "hold_trade": "0"},
        "HYPE.F": {"balance": "50", "hold_trade": "10"},
    }
    cli = SimpleNamespace(balance_ex=lambda: bal_ex, balance=lambda: {})
    kp = KrakenProvider(client=cli)

    usd_free, usd_hold = kp.free_and_locked_balance("USD")
    assert usd_free == pytest.approx(8.83 + 2049.58, abs=1e-4)
    assert usd_hold == pytest.approx(800.0, abs=1e-4)

    hype_free, hype_hold = kp.free_and_locked_balance("HYPE")
    assert hype_free == pytest.approx(40.0)
    assert hype_hold == pytest.approx(10.0)

    bd = kp.usd_cash_breakdown()
    assert bd["USD"] == pytest.approx(8.83, abs=0.01)
    assert bd["USDC"] == pytest.approx(2049.58, abs=0.01)

    all_b = kp.all_free_and_locked_balances(["USD", "HYPE"])
    assert all_b["USD"][0] == pytest.approx(8.83 + 2049.58, abs=1e-4)
    assert all_b["HYPE"] == pytest.approx((40.0, 10.0))


def test_portfolio_valuation_locked_base_falls_back_to_qty_times_price():
    """Locked base inventory without live_prices or locked_base_usd must still value as locked_base_qty * price."""
    from providers.portfolio_valuation import compute_venue_nav_breakdown

    now_s = time.time()
    out = compute_venue_nav_breakdown(
        venue_balances_state={
            "pos:kraken:SPCXxUSD": {
                "venue": "kraken",
                "symbol": "SPCXxUSD",
                "base": "SPCXx",
                "free_base": 10.0,
                "price": 120.0,
                "value_usd": 1200.0,
                "ts": now_s,
            }
        },
        venue_balance_caches={
            "kraken": {
                "fetchtime": now_s,
                "items": {
                    "SPCXx": {"free": 10.0, "locked": 5.0},
                },
            }
        },
        live_prices={},
    )
    # 10 free * 120 + 5 locked * 120 = 1800.0 (not 1200.0)
    assert out["invested_usd"] == pytest.approx(1800.0, abs=0.05)


def test_venue_fee_maintenance_none_cache_dir_and_bnb_burn_cooldown(tmp_path, monkeypatch):
    """run_venue_fee_maintenance(cache_dir=None) preserves other venues; BinanceFeeMaintainer keeps 24h burn cooldown."""
    from providers import venue_fee_maintenance as vfm
    from state_stores.cache_fee_schedule import CacheFeeScheduleStore
    from state_stores.venue_fee_maintenance_state import VenueFeeMaintenanceStateStore

    sched_file = tmp_path / "cache_fee_schedule.json"
    state_file = tmp_path / "venue_fee_maintenance_state.json"
    sched_file.write_text(
        json.dumps(
            {
                "ts": 1000.0,
                "venues": {
                    "kraken": {"fee_spec": {"tier": "K0", "maker_fee_bps": 25.0, "taker_fee_bps": 40.0}},
                },
            }
        ),
        encoding="utf-8",
    )
    state_file.write_text(json.dumps({"ts": 1000.0, "venues": {}}), encoding="utf-8")

    monkeypatch.setattr(CacheFeeScheduleStore, "resolve_schedule_path", classmethod(lambda cls, *_a, **_kw: str(sched_file)))
    monkeypatch.setattr(VenueFeeMaintenanceStateStore, "resolve_path", classmethod(lambda cls, *_a, **_kw: str(state_file)))

    class _DummyBinance(vfm.VenueFeeMaintainerBase):
        venue = "binance"

        def maintain(self, now_ts, prev_venue_state, cfg, *, dry_run=False):
            return {"ts": now_ts, "fee_spec": self.build_fee_spec("VIP0_BNB", 7.5, 7.5), "events": []}

    res = vfm.run_venue_fee_maintenance(
        venues=["binance"],
        force=True,
        cache_dir=None,
        maintainers={"binance": _DummyBinance()},
        now_ts=20000.0,
    )
    assert res["status"] == "ok"
    saved_sched = json.loads(sched_file.read_text(encoding="utf-8"))
    assert "kraken" in saved_sched["venues"] and "binance" in saved_sched["venues"]

    # BinanceFeeMaintainer 24h burn error cooldown must NOT be reset when suppressed
    cli = SimpleNamespace(
        get_bnb_burn_spot_margin=lambda: (_ for _ in ()).throw(RuntimeError("SAPI 403")),
        get_account=lambda: {"balances": [{"asset": "BNB", "free": "1.0", "locked": "0.0"}, {"asset": "USDC", "free": "500.0", "locked": "0.0"}]},
        get_orderbook_ticker=lambda **_kw: {"symbol": "BNBUSDC", "bidPrice": "600.0"},
        get_open_orders=lambda **_kw: [],
        get_trade_fee=lambda **_kw: [],
    )
    maint = vfm.BinanceFeeMaintainer(client=cli)
    cfg = {**vfm.load_fee_maintenance_config(), "kraken_idle_usdc_alert_cooldown_sec": 86400.0}
    t0 = 1_795_500_000.0
    out1 = maint.maintain(t0, {}, cfg, dry_run=False)
    assert out1["last_bnb_burn_error_ts"] == round(t0, 3)
    assert any("Spot BNB Burn" in e.get("title", "") for e in out1["events"])
    # 4h later (< 24h): alert suppressed AND last_bnb_burn_error_ts stays at t0 (not overwritten to t0+14400)
    out2 = maint.maintain(t0 + 14400.0, out1, cfg, dry_run=False)
    assert out2["last_bnb_burn_error_ts"] == round(t0, 3)
    assert not any("Spot BNB Burn" in e.get("title", "") for e in out2["events"])


def test_order_retry_market_ref_price_and_multi_deferral_ttl(tmp_path, monkeypatch):
    """MARKET retry falls back to ref_price when requested_price is None; multi-tick deferral preserves TTL."""
    import order_retry as oq
    import order_retry_worker as orw

    rec_mkt = {"side": "SELL", "requested_price": None, "ref_price": 100.0, "place_kwargs": {"smart": False}}
    assert oq.price_gate_ok(rec_mkt, 100.5) is True
    kw: dict = {}
    orw._prepare_retry_placement_kwargs(rec_mkt, kw, "binance", now=1000.0)
    assert kw["_retry_requested_price"] == 100.0

    # Multi-tick deferral after 1 failure must shift ttl_started_ts by the FULL deferral span
    q_file = tmp_path / "order_retry_queue.jsonl"
    monkeypatch.setattr(oq, "QUEUE_FILE", str(q_file))
    monkeypatch.setattr(oq, "RETRY_TTL_SEC", 1800.0)
    rid = oq.enqueue("BTCUSDC", "SELL", 0.01, {}, requested_price=60000.0, failure_reason="network_error", now=1000.0)
    assert isinstance(rid, str) and rid

    # Attempt 1 fails at t=1060 (60s active)
    c1 = oq.claim([rid], now=1060.0)[0]
    oq.complete_claim(c1, outcome="failure", failure_reason="network_error", now=1060.0)

    # Deferred repeatedly on trend_deferred from t=1400 .. t=3500 (2440s deferred)
    for t_def in (1400.0, 2000.0, 2600.0, 3200.0):
        cd = oq.claim([rid], now=t_def)[0]
        oq.complete_claim(cd, outcome="deferred", failure_reason="trend_deferred", now=t_def)

    # Non-deferred failure at t=3600 -> ttl_started_ts shifted by (3600 - 1060) = 2540s -> active age = 60s < 1800s!
    c2 = oq.claim([rid], now=3600.0)[0]
    oq.complete_claim(c2, outcome="failure", failure_reason="network_error", now=3600.0)
    items = oq.load_all()
    assert len(items) == 1
    assert not oq.is_expired(items[0], now=3600.0)


def test_order_guard_dynamic_mode_queries_provider_when_window_ref_none():
    """check_math_profit_reference in mode='dynamic' queries provider.get_orders even when window_ref is None."""
    import order_guard

    now_ms = int(time.time() * 1000)
    prov = SimpleNamespace(
        name="binance",
        get_orders=lambda sym, side, sec: [{"side": "SELL", "price": 100.0, "timestamp": now_ms - 3600_000}],
    )
    # Buying at 105.0 (-5% below last SELL @ 100.0) MUST be BLOCKED even when window_ref=None
    ok = order_guard.check_math_profit_reference(
        prov,
        "BTCUSDC",
        "BUY",
        105.0,
        profit_percentage=1.0,
        window_ref=None,
        reference_mode="dynamic",
    )
    assert ok is False


def test_t212_provider_fills_from_api_raises_provider_error_on_api_failure():
    """T212Provider._fills_from_api must fail closed (raise ProviderError) when API raises and no cache exists."""
    from providers.ohlc_utils import ProviderError
    from providers.t212_provider import T212Provider

    bad_cli = SimpleNamespace(
        refresh_order_history=lambda **_kw: (_ for _ in ()).throw(RuntimeError("HTTP 429")),
    )
    prov = T212Provider(client=bad_cli)
    with pytest.raises(ProviderError):
        prov._fills_from_api("SPCX_US_EQ", allow_cache_fallback=False)


def test_ai_survival_guard_xstock_zero_fee_and_lifo_prorated_notional_reload(tmp_path):
    """Fee resolver preserves mixed-case Kraken xStocks (0 bps); LIFO uses prorated remaining sell USD."""
    from providers.ai_survival_guard import build_persisted_round_trip_fee_resolver, match_filled_intent_rows_lifo
    from cachepaths import CACHE_FEE_SCHEDULE_FILENAME, resolve_cachedb_filepath

    cdir = tmp_path / "cachedb"
    sched_path = str(resolve_cachedb_filepath(str(cdir / CACHE_FEE_SCHEDULE_FILENAME)))
    os.makedirs(os.path.dirname(sched_path), exist_ok=True)
    with open(sched_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "ts": time.time(),
                "venues": {
                    "kraken": {
                        "ts": time.time(),
                        "fee_spec": {"tier": "K0", "maker_fee_bps": 16.0, "taker_fee_bps": 26.0},
                    }
                },
            },
            fh,
        )
    resolver = build_persisted_round_trip_fee_resolver(str(cdir), now_ts=time.time())
    assert resolver is not None
    assert resolver("kraken", "NVDAxUSD", "LIMIT") == pytest.approx(0.0)

    # LIFO partial reload + net-new BUY exposure must surface in open_buys
    rows = [
        {"ts": 100.0, "inst_key": "binance:BTCUSDC", "side": "SELL", "qty": 10.0, "price": 100.0, "usd": 1000.0},
        {"ts": 200.0, "inst_key": "binance:BTCUSDC", "side": "BUY", "qty": 9.0, "price": 100.0, "usd": 900.0},
        {"ts": 300.0, "inst_key": "binance:BTCUSDC", "side": "BUY", "qty": 10.0, "price": 100.0, "usd": 1000.0},
    ]
    _, open_buys, open_sells = match_filled_intent_rows_lifo(rows)
    assert open_sells == []
    assert len(open_buys) == 1
    assert open_buys[0]["qty"] == pytest.approx(9.0)


def test_kraken_xstock_case_quantity_base_fee_and_attribution_price_merge():
    """Kraken wildcard/remote trades preserve xStock case; base-fee SELL PnL is exact; attribution updates placeholder px."""
    from providers.ai_attribution import _merge_audit_order_entry
    from providers.kraken_provider import KrakenProvider
    from providers.quantity import summarize_fills_position_and_cost
    from providers.venue_ws_protocols import KrakenWsLedgerMixin

    assert KrakenWsLedgerMixin.match_configured_pair("SPCXxUSD", pairs=["*"]) == "SPCXxUSD"
    assert KrakenWsLedgerMixin.match_configured_pair("NVDAxUSD", pairs=["*"]) == "NVDAxUSD"

    seen_pairs = []
    kp = KrakenProvider(client=SimpleNamespace(_private=lambda *_a, **_kw: {}))
    kp.fetch_ledger_fills_by_symbol = lambda _c, pairs=None, **_kw: seen_pairs.extend(pairs or ()) or {"SPCXxUSD": []}
    kp._remote_trade_rows_for_symbol("SPCXxUSD", "SPCXXUSD", 0.0, client=SimpleNamespace(_private=lambda *_a, **_kw: {}))
    assert seen_pairs == ["SPCXxUSD"]

    # Buy 10 @ 100, sell 5 @ 120 with 0.1 base fee -> proceeds 600 - cost 510 = 90.0 (not 102.0)
    summary = summarize_fills_position_and_cost(
        [
            {"side": "BUY", "qty": 10.0, "price": 100.0, "timestamp": 1000},
            {"side": "SELL", "qty": 5.0, "price": 120.0, "fee": 0.1, "fee_asset": "HYPE", "timestamp": 2000},
        ],
        base_asset="HYPE",
        quote_asset="USD",
    )
    assert summary["realized_net"] == pytest.approx(90.0, abs=1e-6)

    # Attribution fill price replaces placeholder submit price
    dst = {"is_fill": False, "price": 100.0, "filled_qty": 0.0, "cost_usd": 0.0, "fee_usd": 0.0, "ts": 100.0}
    src = {"is_fill": True, "price": 98.5, "filled_qty": 1.0, "cost_usd": 98.5, "fee_usd": 0.1, "ts": 105.0}
    _merge_audit_order_entry(dst, src)
    assert dst["is_fill"] is True
    assert dst["price"] == pytest.approx(98.5)


# ---------------------------------------------------------------------------
# Group 3: Intelligence Guards, Quota Router, Evaluators & Delta Gate
# ---------------------------------------------------------------------------


def test_funding_crowding_guard_normalizes_hyperliquid_1h_funding_to_8h():
    """Hyperliquid 1h funding (+200% APR = 0.000228/1h = 0.00182/8h) must trigger FundingCrowdingGuard."""
    from intelligence.external.collectors.derivatives_telemetry_collector import DerivativesTelemetry
    from intelligence.external.guards.funding_crowding_guard import FundingCrowdingGuard

    guard = FundingCrowdingGuard(max_long_funding_rate=0.0005, crowding_policy="downscale", crowded_scale=0.5)
    # 1. With funding_annualized_pct populated (e.g. +200% APR on HYPEUSDC or HL fallback)
    hl_tel = DerivativesTelemetry(
        symbol="HYPEUSDC",
        funding_rate=0.000228,
        predicted_funding_rate=0.000228,
        open_interest=1000.0,
        open_interest_usd=60000.0,
        ts=time.time(),
        funding_annualized_pct=199.73,
    )
    dec_hl = guard._evaluate_external_snapshot("BUY", hl_tel)
    assert dec_hl.suggested_scale == pytest.approx(0.5)
    assert "long_crowding_extreme" in dec_hl.reason

    # 2. Without funding_annualized_pct (fallback via venue_for_symbol("HYPEUSDC") -> native L1 1h -> * 8)
    hl_tel_no_ann = DerivativesTelemetry(
        symbol="HYPEUSDC",
        funding_rate=0.000228,
        predicted_funding_rate=0.000228,
        open_interest=1000.0,
        open_interest_usd=60000.0,
        ts=time.time(),
        funding_annualized_pct=0.0,
    )
    dec_hl2 = guard._evaluate_external_snapshot("BUY", hl_tel_no_ann)
    assert dec_hl2.suggested_scale == pytest.approx(0.5)

    # 3. Standard Binance 8h funding at +0.02%/8h stays normal
    bn_tel = DerivativesTelemetry(
        symbol="BTCUSDC",
        funding_rate=0.0002,
        predicted_funding_rate=0.0002,
        open_interest=1000.0,
        open_interest_usd=60_000_000.0,
        ts=time.time(),
        funding_annualized_pct=21.9,
    )
    dec_bn = guard._evaluate_external_snapshot("BUY", bn_tel)
    assert dec_bn.allowed is True and dec_bn.suggested_scale == pytest.approx(1.0)


def test_clean_guard_symbol_key_and_pretrade_xstock_refresh(tmp_path, monkeypatch):
    """clean_guard_symbol_key separates SPCXxUSD vs SPCX_US_EQ; pretrade refresh finds mixed-case xStock files."""
    from cachepaths import CACHE_ORDERBOOK_DEPTH_PREFIX, resolve_cachedb_filepath
    from intelligence.internal.guards.guard_decision import clean_guard_symbol_key
    from intelligence.sentiment.collectors import pretrade_telemetry_collector as ptc

    assert clean_guard_symbol_key("SPCXxUSD") == "SPCXxUSD"
    assert clean_guard_symbol_key("SPCX_US_EQ") == "SPCX_US_EQ"
    assert clean_guard_symbol_key("ANTxUSD") == "ANTxUSD"
    assert clean_guard_symbol_key("NVDA_US_EQ") == "NVDA_US_EQ"
    assert clean_guard_symbol_key("hype/usdc") == "HYPEUSDC"

    cdir = tmp_path / "cachedb"
    ob_path = str(resolve_cachedb_filepath(str(cdir / f"{CACHE_ORDERBOOK_DEPTH_PREFIX}SPCXxUSD.json")))
    os.makedirs(os.path.dirname(ob_path), exist_ok=True)
    with open(ob_path, "w", encoding="utf-8") as fh:
        json.dump({"ts": time.time(), "symbol": "SPCXxUSD"}, fh)

    called_syms = []
    monkeypatch.setattr(
        ptc,
        "ensure_fresh_symbol_microstructure",
        lambda _cd, sym, **_kw: called_syms.append(sym) or True,
    )
    ok = ptc._ensure_fresh_pretrade_microstructure(
        str(cdir),
        "SPCXxUSD",
        ["SPCXxUSD"],
        True,
        True,
        ptc._default_read_json_cached,
        allow_network=None,
    )
    assert ok is True
    assert called_syms == ["SPCXxUSD"]


def test_llm_quota_router_filters_unrecognized_model_with_paid_credits(tmp_path, monkeypatch):
    """Unrecognized/dead models must be filtered out even when available_credits > 0."""
    from intelligence.sentiment.llm_quota_router import LlmQuotaRouterMixin

    q_file = tmp_path / "llm_quota_status.json"
    q_file.write_text(
        json.dumps({"available_credits": 25.0, "buckets": {"gemini-4-dead": 1.0, "gemini-4-ok": 1.0}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(LlmQuotaRouterMixin, "_get_quota_state_path", classmethod(lambda cls: str(q_file)))
    LlmQuotaRouterMixin._record_model_quota_exhausted("gemini-4-dead", ttl_sec=3600.0, model_unrecognized=True)

    snap = json.loads(q_file.read_text(encoding="utf-8"))
    assert snap["available_credits"] == pytest.approx(25.0)
    filtered = LlmQuotaRouterMixin.filter_models_with_confirmed_credits(
        ["gemini-4-dead", "gemini-4-ok"], snap
    )
    assert filtered == ["gemini-4-ok"]


def test_delta_gate_timeless_geo_shock_and_unmasked_trade_plan_invalidation():
    """Delta gate wakes once on timeless CRITICAL_SHOCK and preserves -xhigh on masked trade_plan_invalidated."""
    from orchestratorOS.supervisor.crypto_executor_delta_gate import (
        evaluate_crypto_executor_delta_gate,
        is_extreme_stakes_delta_gate_wakeup,
    )

    now_s = 1_795_500_000.0
    sensors_geo = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 60000.0}},
        portfolio_summary={},
        sentiment_advisor={},
        geopolitical_threat={"threat_level": "CRITICAL_SHOCK", "risk_score": 0.92},
        source_timestamps={},
    )
    prev_eval = {
        "ts": now_s - 120.0,
        "delta_gate_meta": {
            "eval_prices": {"BTCUSDC": 60000.0},
            "geo_ts": 0.0,
            "geo_verdict": "LOW",
        },
    }
    skip, reason, high_eff, meta = evaluate_crypto_executor_delta_gate(
        sensors_geo, prev_eval, now_ts=now_s, min_price_move_pct=1.0, max_idle_sec=1800.0
    )
    assert skip is False and reason == "geo_update" and high_eff is True
    # After acknowledging the same timeless CRITICAL_SHOCK verdict, quiet flat skips (no infinite loop)
    prev_ack = {"ts": now_s, "delta_gate_meta": meta}
    skip2, reason2, _, _ = evaluate_crypto_executor_delta_gate(
        sensors_geo, prev_ack, now_ts=now_s + 60.0, min_price_move_pct=1.0, max_idle_sec=1800.0
    )
    assert skip2 is True and reason2.startswith("quiet_flat")

    # Masked trade_plan_invalidated under focus_symbols still triggers extreme-stakes (-xhigh)
    sensors_tp = SimpleNamespace(
        prices_and_trends={"BTCUSDC": {"price": 57000.0}},
        portfolio_summary={
            "tradable_positions": [{"venue": "binance", "symbol": "BTCUSDC", "free_base": 0.1, "price": 57000.0, "value_usd": 5700.0}],
            "active_ai_trade_plans": [
                {
                    "venue": "binance",
                    "symbol": "BTCUSDC",
                    "side": "BUY",
                    "invalidation_px": 58000.0,
                    "target_px": 64000.0,
                }
            ],
        },
        geopolitical_threat={},
        source_timestamps={},
    )
    prev_tp = {
        "ts": now_s - 60.0,
        "delta_gate_meta": {"eval_prices": {"BTCUSDC": 60000.0}, "plan_states": {"binance:BTCUSDC:BUY": "ACTIVE"}},
    }
    assert is_extreme_stakes_delta_gate_wakeup(
        "focus_symbols(BTCUSDC)", sensors=sensors_tp, prev_eval=prev_tp
    ) is True


def test_structural_7d_wave_evaluator_and_sibling_pred_funding_sync():
    """Structural7dWaveEvaluator calls compute_cross_btc_metrics cleanly; sibling sync copies pred_funding_rate."""
    from intelligence.sentiment.evaluators.microstructure_evaluator import reconcile_sibling_flow_and_liq_regimes
    from intelligence.sentiment.evaluators.price_series_evaluator import Structural7dWaveEvaluator

    base_ms = 1_795_500_000_000
    alt_s = [[base_ms + i * 300_000, 100.0 + i * 2.0] for i in range(6)]
    btc_s = [[base_ms + i * 300_000, 60000.0 + i * 200.0] for i in range(6)]
    res = Structural7dWaveEvaluator().evaluate(alt_s, symbol="ETHUSDC", btc_vals_7d=btc_s)
    assert isinstance(res, dict) and "alt_btc_dd_24h_high_pct" in res

    micro = {
        "BTCUSDC": {
            "oi_usd": 1_000_000_000.0,
            "funding_rate": 0.0001,
            "pred_funding_rate": 0.0002,
            "funding_annualized_pct": 10.95,
            "_deriv_ts": 1000.0,
        },
        "BTCUSDT": {
            "oi_usd": 1_010_000_000.0,
            "funding_rate": -0.0002,
            "pred_funding_rate": -0.0003,
            "funding_annualized_pct": -21.9,
            "_deriv_ts": 1000.0,
        },
    }
    reconcile_sibling_flow_and_liq_regimes(micro, {"BTCUSDC": {"price": 60000.0}, "BTCUSDT": {"price": 60000.0}})
    assert micro["BTCUSDT"]["funding_rate"] == micro["BTCUSDC"]["funding_rate"]
    assert micro["BTCUSDT"]["pred_funding_rate"] == micro["BTCUSDC"]["pred_funding_rate"]


def test_portfolio_positions_prunes_disabled_and_observe_only_symbols(tmp_path):
    """PortfolioPositionsStateStore.upsert_locked prunes dropped symbols while preserving closed-RTH tradable equities."""
    from providers.portfolio_state_store import load_portfolio_positions_state_dict, upsert_portfolio_positions_snapshot

    cdb = tmp_path / "cachedb"
    pos_path = tmp_path / "statedb" / "portfolio" / "portfolio_positions_state.json"
    pos_path.parent.mkdir(parents=True, exist_ok=True)
    seed = {
        "pos:binance:BTCUSDC": {"venue": "binance", "symbol": "BTCUSDC", "free_base": 0.01, "value_usd": 600.0},
        "pos:kraken:ADAUSD": {"venue": "kraken", "symbol": "ADAUSD", "free_base": 1.0, "value_usd": 0.15},
        "pos:kraken:ANTxUSD": {"venue": "kraken", "symbol": "ANTxUSD", "free_base": 0.01, "value_usd": 0.9},
        "pos:t212:NVDA_US_EQ": {"venue": "t212", "symbol": "NVDA_US_EQ", "free_base": 1.5, "value_usd": 220.0},
    }
    assert upsert_portfolio_positions_snapshot(str(pos_path), seed) is True
    assert upsert_portfolio_positions_snapshot(
        str(pos_path),
        {"pos:binance:BTCUSDC": {"venue": "binance", "symbol": "BTCUSDC", "free_base": 0.02, "value_usd": 1200.0}},
        drop_symbols={"ADAUSD", "TAOUSD", "ANTXUSD", "ANT_US_EQ"},
    ) is True
    loaded = load_portfolio_positions_state_dict(str(cdb))
    assert "pos:binance:BTCUSDC" in loaded
    assert "pos:t212:NVDA_US_EQ" in loaded
    assert "pos:kraken:ADAUSD" not in loaded
    assert "pos:kraken:ANTxUSD" not in loaded


def test_survival_and_microstructure_refresh_expired_t_trend_entries(monkeypatch):
    """Expired cache_T_trend entries (>7d TTL) trigger estimate_T refresh when allow_network=True; synthetic entries without ts stay untouched."""
    import time as _time
    from intelligence.internal.state import survival as surv
    from intelligence.sentiment.evaluators.microstructure_evaluator import enrich_cross_venue_trends

    # Dynamic anchor: the internal freshness gate compares against real time.time(), so a fixed
    # historical now_s ages past the 7d TTL and turns the "fresh" entry stale (time-bomb).
    now_s = _time.time()
    stale_ent = {"T": 7, "n": 180, "median_d": 3.0, "p90_d": 6.5, "ts": now_s - 10.0 * 86400.0}
    fresh_ent = {"T": 9, "n": 200, "median_d": 3.4, "p90_d": 7.2, "ts": now_s - 60.0}
    assert surv.is_t_cache_entry_fresh(stale_ent, now_ts=now_s) is False
    assert surv.is_t_cache_entry_fresh(fresh_ent, now_ts=now_s) is True
    assert surv.is_t_cache_entry_fresh({"median_d": 3.0, "p90_d": 6.5}, missing_ts_is_fresh=True, now_ts=now_s) is True

    calls: list[str] = []

    def _fake_est(sym: str) -> dict:
        calls.append(sym)
        return dict(fresh_ent)

    monkeypatch.setattr(surv, "get_cached_t_entry", lambda _s: dict(stale_ent))
    monkeypatch.setattr(surv, "estimate_T", _fake_est)
    surv._ON_DEMAND_T_MISS_TS.clear()

    m = surv.get_trend_survival_metrics("BTCUSDC", trend_duration_seconds=3600.0, allow_network=True)
    assert calls == ["BTCUSDC"]
    assert m["p90_days"] == 7.2

    calls.clear()
    pt = {"BTCUSDC": {"price": 60000.0}, "ETHUSDC": {"price": 1700.0}}
    t_map = {"BTCUSDC": dict(stale_ent), "ETHUSDC": {"median_d": 2.5, "p90_d": 5.5}}
    enrich_cross_venue_trends(pt, {}, {}, {}, {}, t_map, {}, allow_network=True, estimate_t_fn=_fake_est)
    assert calls == ["BTCUSDC"]
    assert pt["BTCUSDC"]["weibull_p90_d"] == 7.2
    assert pt["ETHUSDC"]["weibull_p90_d"] == 5.5


def test_portfolio_collector_formulaic_l3_freshness_avoids_spurious_rest():
    """Layer 3 balance/open-order freshness bounds scale from cacheaccount sync intervals (covering 85s bal / 40s open)."""
    from cacheaccount import BALANCE_SYNC_INTERVAL_SEC, OPEN_ORDER_SYNC_INTERVAL_SEC
    from intelligence.sentiment.collectors.portfolio_collector import (
        FRESH_BALANCE_CACHE_SYNC_MULTIPLIER,
        FRESH_OPEN_ORDERS_CACHE_SYNC_MULTIPLIER,
        resolve_fresh_balance_cache_max_age_sec,
        resolve_fresh_open_orders_cache_max_age_sec,
    )

    bal_max = resolve_fresh_balance_cache_max_age_sec()
    oo_max = resolve_fresh_open_orders_cache_max_age_sec()
    assert bal_max == pytest.approx(FRESH_BALANCE_CACHE_SYNC_MULTIPLIER * BALANCE_SYNC_INTERVAL_SEC)
    assert oo_max == pytest.approx(FRESH_OPEN_ORDERS_CACHE_SYNC_MULTIPLIER * OPEN_ORDER_SYNC_INTERVAL_SEC)
    assert bal_max >= 120.0
    assert oo_max >= 45.0


def test_pass11_platforms_newcoins_attribution_and_audit_invariants_and_crosschecks(tmp_path, monkeypatch):
    """[PASS11] Invariants & cross-checks for price platform failure backoff/cache mtime, newcoins preservation, attribution partial-fill merge, and execution_audit inode cache."""
    import os
    from types import SimpleNamespace
    import market_monitor.newcoinsdiscovery as ncd
    import market_monitor.priceplatforms as pp
    from providers.ai_attribution import _evaluate_execution_audit_actors, _merge_audit_order_entry
    import providers.execution_audit as ea

    # 1. Pure invariant + cross-check: BinancePricePlatform retries after 60s failure backoff (not 3600s) via supports_symbol()
    clock = {"now": 1_700_000_000.0}
    monkeypatch.setattr(pp.time, "time", lambda: clock["now"])
    bn_calls = {"n": 0}

    def _bn_fetch(*_a, **_kw):
        bn_calls["n"] += 1
        if bn_calls["n"] == 1:
            raise RuntimeError("transient 502")
        return {
            "symbols": [
                {"symbol": "NEWAIUSDC", "baseAsset": "NEWAI", "quoteAsset": "USDC", "status": "TRADING"},
                {"symbol": "BTCUSDC", "baseAsset": "BTC", "quoteAsset": "USDC", "status": "TRADING"},
            ]
        }

    monkeypatch.setattr(pp.BinancePricePlatform, "_fetch_json_get", staticmethod(_bn_fetch))
    bp = pp.BinancePricePlatform()
    assert bp._last_refresh_failed is True
    assert bp.supports_symbol("NEWAIUSDC") is False
    assert bn_calls["n"] == 1

    # 30s later -> still within 60s failure backoff (no retry storm)
    clock["now"] += 30.0
    assert bp.supports_symbol("NEWAIUSDC") is False
    assert bn_calls["n"] == 1

    # 65s after initial failure -> retries (well before 3600s!) and discovers NEWAIUSDC
    clock["now"] += 35.0
    assert bp.supports_symbol("NEWAIUSDC") is True
    assert bn_calls["n"] == 2
    assert bp._last_refresh_failed is False

    # 120s after SUCCESS -> stays within 3600s normal interval (no premature refresh)
    clock["now"] += 120.0
    assert bp.supports_symbol("NEWAIUSDC") is True
    assert bn_calls["n"] == 2

    # 2. Pure invariant: CoinMarketCapPricePlatform disk cache rejects stale .previous masked by corrupt fresh primary & future mtime,
    #    and empty API payload preserves prior _supported_symbols / _all_listings with failure backoff.
    cmc = pp.CoinMarketCapPricePlatform(api_key=None)
    cmc.api_key = "test-key"
    cmc_file = tmp_path / "cmc_listings_cache.json"
    cmc_prev = tmp_path / "cmc_listings_cache.json.previous"
    cmc._cache_file = str(cmc_file)
    cmc_file.write_text("{corrupt", encoding="utf-8")
    cmc_prev.write_text(json.dumps({"TAO": {"id": 1, "name": "Bittensor", "slug": "bittensor"}}), encoding="utf-8")
    os.utime(cmc_file, (clock["now"] - 5.0, clock["now"] - 5.0))
    os.utime(cmc_prev, (clock["now"] - 200_000.0, clock["now"] - 200_000.0))
    assert cmc._load_symbols_from_disk_cache(max_age_s=86400.0) is False

    # Far-future mtime on primary is rejected
    cmc_file.write_text(json.dumps({"SOL": {"id": 2, "name": "Solana", "slug": "solana"}}), encoding="utf-8")
    os.utime(cmc_file, (clock["now"] + 600.0, clock["now"] + 600.0))
    assert cmc._load_symbols_from_disk_cache(max_age_s=86400.0) is False

    # Fresh .previous is loaded when primary is corrupt
    cmc_file.write_text("{corrupt", encoding="utf-8")
    os.utime(cmc_prev, (clock["now"] - 100.0, clock["now"] - 100.0))
    assert cmc._load_symbols_from_disk_cache(max_age_s=86400.0) is True
    assert "TAO" in cmc._supported_symbols
    assert cmc._last_refresh == pytest.approx(clock["now"] - 100.0)

    # Empty remote payload preserves existing symbols/listings and sets failure backoff
    cmc._cache_file = str(tmp_path / "cmc_empty_test.json")
    monkeypatch.setattr(pp.CoinMarketCapPricePlatform, "_fetch_json_get", staticmethod(lambda *_a, **_kw: {"data": []}))
    cmc._load_symbols()
    assert "TAO" in cmc._supported_symbols
    assert "TAO" in cmc._all_listings
    assert cmc._last_refresh_failed is True

    # 3. Pure invariants + cross-check: BinanceNewListingsSource & DexScreenerSource preserve baseline/cache on outage;
    #    NewCoinsMonitor normalizes ms symbol_added_time during cleanup.
    b_src = object.__new__(ncd.BinanceNewListingsSource)
    b_src.base_url = "https://api.binance.com/api/v3"
    b_src._new_listings = []
    b_src._historical_symbols = {"BTCUSDC", "ETHUSDC"}
    b_src._last_refresh = 1000.0
    monkeypatch.setattr(b_src, "_fetch_endpoint_json", lambda *_a, **_kw: None)
    b_src.refresh()
    assert b_src._historical_symbols == {"BTCUSDC", "ETHUSDC"}
    assert b_src._last_refresh == 1000.0
    monkeypatch.setattr(
        b_src,
        "_fetch_endpoint_json",
        lambda *_a, **_kw: {
            "symbols": [
                {"symbol": "BTCUSDC", "baseAsset": "BTC", "quoteAsset": "USDC", "status": "TRADING"},
                {"symbol": "ETHUSDC", "baseAsset": "ETH", "quoteAsset": "USDC", "status": "TRADING"},
                {"symbol": "ZETAUSDC", "baseAsset": "ZETA", "quoteAsset": "USDC", "status": "TRADING"},
            ]
        },
    )
    b_src.refresh()
    assert any(c["symbol"] == "ZETA" for c in b_src._new_listings)

    d_src = object.__new__(ncd.DexScreenerSource)
    d_src.base_url = "https://api.dexscreener.com/latest/dex"
    d_src._cache = [{"symbol": "KEEP", "added_at": time.time()}]
    d_src._last_refresh = 2000.0
    monkeypatch.setattr(d_src, "_http_get", lambda *_a, **_kw: SimpleNamespace(status_code=503))
    d_src.refresh()
    assert len(d_src._cache) == 1 and d_src._cache[0]["symbol"] == "KEEP"
    assert d_src._last_refresh == 2000.0
    monkeypatch.setattr(d_src, "_http_get", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("timeout")))
    d_src.refresh()
    assert len(d_src._cache) == 1 and d_src._cache[0]["symbol"] == "KEEP"

    removed_syms = []
    pm_stub = SimpleNamespace(
        symbol_added_time={"OLDMS": (time.time() - 45 * 86400.0) * 1000.0, "FRESHMS": (time.time() - 2 * 86400.0) * 1000.0},
        remove_symbol=lambda sym, reason="": removed_syms.append(sym),
    )
    ncm = object.__new__(ncd.NewCoinsMonitor)
    ncm.price_monitor = pm_stub
    ncm.all_symbols = {"OLDMS", "FRESHMS"}
    ncm._lock = ncd.threading.RLock()
    ncm.cleanup_old_new_coins()
    assert removed_syms == ["OLDMS"]
    assert ncm.all_symbols == {"FRESHMS"}

    # 4. Pure invariant + cross-check: _merge_audit_order_entry upgrades partial-fill price on larger cumulative fill
    dst = {"is_fill": True, "price": 100.0, "filled_qty": 1.0, "cost_usd": 100.0, "fee_usd": 0.1, "ts": 100.0}
    src = {"is_fill": True, "price": 102.0, "filled_qty": 2.0, "cost_usd": 204.0, "fee_usd": 0.2, "ts": 105.0}
    _merge_audit_order_entry(dst, src)
    assert dst["filled_qty"] == pytest.approx(2.0)
    assert dst["cost_usd"] == pytest.approx(204.0)
    assert dst["price"] == pytest.approx(102.0)

    # Also derives weighted avg price from cost/qty when upgraded cumulative fill omits price
    dst2 = {"is_fill": True, "price": 100.0, "filled_qty": 1.0, "cost_usd": 100.0, "fee_usd": 0.1, "ts": 100.0}
    src2 = {"is_fill": True, "price": 0.0, "filled_qty": 4.0, "cost_usd": 420.0, "fee_usd": 0.4, "ts": 106.0}
    _merge_audit_order_entry(dst2, src2)
    assert dst2["price"] == pytest.approx(105.0)

    # End-to-end actor evaluation merges intent:<iid> partial fill into venue orderId full fill,
    # parses string market flag, and uses upgraded fill price (52.0, not stale 50.0) in matched round-trip PnL
    t_now = 1_700_000_500.0
    seen_order_types: list[str] = []

    def _fee_spy(ven: str, sym: str, ot: str) -> float:
        seen_order_types.append(ot)
        return 0.0

    actor_res = _evaluate_execution_audit_actors(
        [
            {"event": "order_status", "ts": t_now - 30.0, "venue": "hyperliquid", "symbol": "HYPEUSDC", "intent_id": "iid-1", "side": "BUY", "market": "true", "status": "PARTIALLY_FILLED", "filled_qty": 1.0, "cost": 50.0, "price": 50.0},
            {"event": "order_terminal", "ts": t_now - 20.0, "venue": "hyperliquid", "symbol": "HYPEUSDC", "intent_id": "iid-1", "order_id": "oid-9", "side": "BUY", "status": "FILLED", "filled_qty": 2.0, "cost": 104.0, "price": 52.0},
            {"event": "order_terminal", "ts": t_now - 10.0, "venue": "hyperliquid", "symbol": "HYPEUSDC", "intent_id": "iid-2", "order_id": "oid-10", "side": "SELL", "status": "FILLED", "filled_qty": 2.0, "cost": 120.0, "price": 60.0},
        ],
        known_ai_order_ids=set(),
        cutoff_ts=t_now - 3600.0,
        eff_now=t_now,
        scope="crypto",
        fee_resolver=_fee_spy,
    )
    assert "MARKET" in seen_order_types
    assert actor_res["by_actor"]["OTHER"]["buy_notional_usd"] == pytest.approx(104.0)
    assert actor_res["by_actor"]["OTHER"]["realized_net_usd"] == pytest.approx(16.0)

    # 5. Pure invariant: _read_audit_intent_records invalidates on atomic inode replacement with identical size+mtime and evicts on delete
    ea._AUDIT_FILE_RECORDS_CACHE.clear()
    audit_file = tmp_path / "execution_audit_2026-11-27.jsonl"
    rec_a = json.dumps({"event": "order_terminal", "intent_id": "intent_AAAA", "order_id": "111"}) + "\n"
    rec_b = json.dumps({"event": "order_terminal", "intent_id": "intent_BBBB", "order_id": "222"}) + "\n"
    assert len(rec_a) == len(rec_b)
    audit_file.write_text(rec_a, encoding="utf-8")
    st_a = os.stat(audit_file)
    assert [r["intent_id"] for r in ea._read_audit_intent_records(str(audit_file))] == ["intent_AAAA"]

    alt_file = tmp_path / "execution_audit_alt.jsonl"
    alt_file.write_text(rec_b, encoding="utf-8")
    os.utime(alt_file, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
    os.replace(alt_file, audit_file)
    assert [r["intent_id"] for r in ea._read_audit_intent_records(str(audit_file))] == ["intent_BBBB"]

    os.unlink(audit_file)
    assert ea._read_audit_intent_records(str(audit_file)) == []
    assert str(audit_file) not in ea._AUDIT_FILE_RECORDS_CACHE


def test_wave_f_zone3_caches_state_funding_quota_cli_and_scorecard_regressions(tmp_path, monkeypatch):
    """Wave F (Zone 3): quota runtime_unrecognized preservation, scoped symbol variants, funding cadence/HL fallback, atomic_write_jsonl allow_nan, drop_symbols-only upsert, clean disk reader, compact_jsonl lock, telemetry filename, scorecard positions, and CLI fallback."""
    import threading
    import time as _time
    from types import SimpleNamespace
    import cachepaths as cp
    import cachetrend as ct
    import state_io as sio
    from cacheInterface import CacheManagerInterface
    from intelligence.external.collectors.derivatives_telemetry_collector import DerivativesTelemetry
    from intelligence.external.collectors.whale_positioning_collector import WhalePositioningCollector, WhalePositioningSnapshot
    from intelligence.external.guards.funding_crowding_guard import FundingCrowdingGuard
    from intelligence.internal.state import volatility as vol_mod
    from intelligence.macro_sentiment_ssot import _load_cached_symbol_telemetry_dict, normalize_funding_8h_and_apr
    from intelligence.sentiment.collectors import guard_probe_collector as gpc
    from intelligence.sentiment.llm_client import LlmClient
    from intelligence.sentiment.llm_quota_router import LlmQuotaRouterMixin, _resolve_oauth_account_fp
    from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
    from providers.ai_survival_guard import _resolve_live_price_for_symbol
    from providers.portfolio_state_store import load_portfolio_positions_state_dict, upsert_portfolio_positions_snapshot

    now_s = _time.time()

    # 1. scoped_cache_symbol_variants prevents equity <-> crypto and pure-crypto <-> xStock cross-contamination
    eq_vars = cp.scoped_cache_symbol_variants("COIN_US_EQ", venue="t212", include_base=True)
    assert "COIN_US_EQ" in eq_vars and "COINUSDC" not in eq_vars and "COINxUSD" not in eq_vars
    cr_vars = cp.scoped_cache_symbol_variants("COINUSDC", venue="binance", include_base=True)
    assert "COINUSDC" in cr_vars and "COIN_US_EQ" not in cr_vars and "COINxUSD" not in cr_vars
    xst_vars = cp.scoped_cache_symbol_variants("NVDAxUSD", venue="kraken")
    assert "NVDAxUSD" in xst_vars and "NVDA_US_EQ" not in xst_vars
    assert _resolve_live_price_for_symbol({"COINUSDC": 1.25}, "t212", "COIN_US_EQ") is None
    assert _resolve_live_price_for_symbol({"COIN_US_EQ": 250.0}, "binance", "COINUSDC") is None
    assert "COIN_US_EQ" not in vol_mod._vol_symbol_variants("COINUSDC")
    assert gpc._lookup_symbol_entry({"COIN_US_EQ": {"price": 250.0}}, "binance", "COINUSDC") is None

    # 2. normalize_funding_8h_and_apr + FundingCrowdingGuard 4h cadence + HL whale-fallback taker_ratio=9.99 & 1h interval
    r8, apr = normalize_funding_8h_and_apr(0.0003, interval_hours=4.0)
    assert r8 == pytest.approx(0.0006)
    assert apr == pytest.approx(round(0.0003 * 6.0 * 365.0 * 100.0, 2))
    fcg = FundingCrowdingGuard(max_long_funding_rate=0.0005, crowding_policy="defer")
    dec_4h = fcg._evaluate_external_snapshot(
        "BUY",
        DerivativesTelemetry(
            symbol="TAOUSDT",
            funding_rate=0.0003,
            predicted_funding_rate=0.0,
            open_interest=0.0,
            open_interest_usd=0.0,
            funding_annualized_pct=0.0,
            funding_interval_hours=4.0,
            ts=now_s,
        ),
    )
    assert dec_4h.allowed is False and "long_crowding_extreme" in dec_4h.reason
    w_col = WhalePositioningCollector(cache_dir=str(tmp_path))
    monkeypatch.setattr(w_col, "_fetch_json_dict", lambda *_a, **_kw: {"result_list": [{"px": "25.0", "sz": "4.0", "side": "B", "time": int(now_s * 1000)}]})
    monkeypatch.setattr(w_col, "_resolve_cached_funding_rate", lambda _s, now=None: None)
    monkeypatch.setattr(w_col, "_fetch_hyperliquid_asset_ctx", lambda _s, timeout=4.0: {"openInterest": "100", "markPx": "25.0", "funding": "0.0001"})
    w_snap = w_col._fetch_hyperliquid_whale_fallback("HYPEUSDC", 0.0, now_s, cached=None)
    assert w_snap is not None
    assert w_snap.taker_buy_sell_ratio == pytest.approx(9.99)
    assert w_snap.funding_interval_hours == pytest.approx(1.0)
    assert WhalePositioningSnapshot.from_dict(w_snap.to_dict()).funding_interval_hours == pytest.approx(1.0)

    # 3. state_io.atomic_write_jsonl rejects NaN by default
    jsonl_p = tmp_path / "records.jsonl"
    with pytest.raises(ValueError):
        sio.atomic_write_jsonl(str(jsonl_p), [{"x": float("nan")}])
    sio.atomic_write_jsonl(str(jsonl_p), [{"x": 1.5}])
    assert json.loads(jsonl_p.read_text(encoding="utf-8").strip()) == {"x": 1.5}

    # 4. PortfolioPositionsStateStore.upsert_locked honors drop_symbols even when updated_positions has no pos:* keys
    cdb = tmp_path / "cachedb"
    pos_path = tmp_path / "statedb" / "portfolio" / "portfolio_positions_state.json"
    pos_path.parent.mkdir(parents=True, exist_ok=True)
    assert upsert_portfolio_positions_snapshot(
        str(pos_path),
        {"pos:binance:ADAUSDC": {"venue": "binance", "symbol": "ADAUSDC", "value_usd": 50.0}},
    ) is True
    assert "pos:binance:ADAUSDC" in load_portfolio_positions_state_dict(str(cdb))
    assert upsert_portfolio_positions_snapshot(str(pos_path), {}, drop_symbols={"ADAUSDC"}) is True
    assert load_portfolio_positions_state_dict(str(cdb)) == {}

    # 5. CacheShortTrendManager clean MODE_DISK_READER prefers fresh disk over stale _mem
    st_file = tmp_path / "cache_short_trend.json"
    st_file.write_text(json.dumps({"BTCUSDC": {"current_price": 71000.0, "ts": now_s}}), encoding="utf-8")
    mgr = ct.CacheShortTrendManager(["BTCUSDC"], filename=str(st_file), data_sync_mode=ct.CacheShortTrendManager.MODE_DISK_READER)
    mgr._mem["BTCUSDC"] = {"current_price": 50000.0, "ts": now_s - 500.0}
    snap_disk = mgr.get_snapshot("BTCUSDC")
    assert snap_disk is not None and snap_disk["current_price"] == pytest.approx(71000.0)

    # 6. _load_cached_symbol_telemetry_dict preserves _US_EQ / mixed-case xStock filenames via telemetry_cache_file_path
    eq_file = tmp_path / "whale_snapshot_NVDA_US_EQ.json"
    eq_file.write_text(json.dumps({"symbol": "NVDA_US_EQ", "ts": now_s, "top_traders_long_pct": 0.61}), encoding="utf-8")
    loaded_eq = _load_cached_symbol_telemetry_dict(str(tmp_path), "whale_snapshot_", symbols=["NVDA_US_EQ"])
    assert loaded_eq is not None and loaded_eq["symbol"] == "NVDA_US_EQ"

    # 7. CacheManagerInterface.compact_jsonl holds self.lock when calling _restore_memory_state_locked on exception
    class _DummyCM(CacheManagerInterface):
        def get_remote_items(self, *a, **kw):
            return []

    cm = object.__new__(_DummyCM)
    cm.append_persist = True
    cm.lock = threading.RLock()
    lock_held_during_restore: list[bool] = []
    cm._generation_lock = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    cm._restore_memory_state_locked = lambda _orig: lock_held_during_restore.append(cm.lock._is_owned())
    cm._log_cache_file_error = lambda _op, _e: False
    assert cm.compact_jsonl() is False
    assert lock_held_during_restore == [True]

    # 8. probe_live_model_quota preserves unexpired runtime_unrecognized across refreshes
    tok_obj = {"access_token": "tok_1"}
    (tmp_path / "antigravity-oauth-token").write_text(json.dumps(tok_obj), encoding="utf-8")
    tok_fp = _resolve_oauth_account_fp(tok_obj, {}, "tok_1")
    q_path = tmp_path / "llm_quota_state.json"
    q_path.write_text(
        json.dumps({
            "oauth_token_fp": tok_fp,
            "runtime_unrecognized": {"bad-model": now_s + 3600.0, "expired-model": now_s - 10.0},
            "buckets": {},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(LlmQuotaRouterMixin, "_quota_io", classmethod(lambda cls: (str(q_path), sio.read_json_dict, sio.save_json_state)))
    monkeypatch.setattr(
        "intelligence.sentiment.llm_quota_router.fetch_json_post",
        lambda url, payload=None, **_kw: (
            {"paidTier": {"id": "pro"}, "cloudaicompanionProject": "proj_1"}
            if "loadCodeAssist" in str(url)
            else {"buckets": [{"modelId": "gemini-2.5-pro", "remainingFraction": 0.9}]}
        ),
    )
    monkeypatch.setattr(LlmQuotaRouterMixin, "_maybe_notify_low_quota", classmethod(lambda cls, _s: None))
    q_snap = LlmQuotaRouterMixin.probe_live_model_quota(bot_cli_base=str(tmp_path), force_refresh=True)
    assert q_snap is not None
    assert "bad-model" in (q_snap.get("runtime_unrecognized") or {})
    assert "expired-model" not in (q_snap.get("runtime_unrecognized") or {})

    # 9. LlmClient._resolve_agy_cli_fallback_model falls back to agy default model and never leaks external transport prefixes
    cli = LlmClient(model="qwen_cli:coder-model", fallback_models=["claude_code:sonnet"])
    fb_model = cli._resolve_agy_cli_fallback_model(base_cli_model="qwen_cli:coder-model", now=now_s)
    assert fb_model and not fb_model.startswith(("qwen_cli:", "claude_code:", "openai_compat:"))

    # 10. AutonomousIntentGateway._load_tradable_positions_for_scorecard reads Layer 5 positions for scorecard filtering
    gw = object.__new__(AutonomousIntentGateway)
    gw.cache_dir = str(cdb)
    assert upsert_portfolio_positions_snapshot(
        str(pos_path),
        {"pos:binance:BTCUSDC": {"venue": "binance", "symbol": "BTCUSDC", "value_usd": 250.0, "locked_base_usd": 0.0}},
    ) is True
    sc_pos = gw._load_tradable_positions_for_scorecard()
    assert sc_pos is not None and any(p["symbol"] == "BTCUSDC" and p["venue"] == "binance" for p in sc_pos)


def test_wave_g_paper_isolation_spot_engine_watchdog_tradeall_cancel_xstock_and_opnote(tmp_path, monkeypatch):
    """[WAVE-G] Regressions for paper state isolation (Kraken/T212/xStock), spot_engine monotonic intent_seq,
    pricewatcher dead .thread detection, tradeall transient cancel retention, xStock ledger refid priority, and operator note cap."""
    import os
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    # pricewatcher requires these at import; without a .env (fresh worktree, CI) the test must not depend on file order.
    monkeypatch.setenv("CMC_API_KEY", os.environ.get("CMC_API_KEY") or "test-cmc-key")
    monkeypatch.setenv("NTFY_TOPIC_PRICE", os.environ.get("NTFY_TOPIC_PRICE") or "ntfy-price-test")
    import kraken.kraken_xstock_watch as kxw
    import market_monitor.pricewatcher as pw
    import strategies.spot_engine as se
    import strategies.state_store as ss
    import t212.strategy as t212_strat
    import tradeall
    from intelligence.sentiment.evaluators.long_horizon_evaluator import parse_operator_regime_note_text
    from test_kraken_strategy_provider_live import FakeExecutor, _strategy

    # 1. G1: resolve_bot_state_dir isolates paper state from live state across venues, and T212 Strategy honors state_dir
    def _fake_venue_dir(venue: str) -> str:
        d = tmp_path / "statedb" / "bots" / str(venue).lower()
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    monkeypatch.setattr(ss, "resolve_venue_runtime_dir", _fake_venue_dir)
    monkeypatch.setattr(kxw, "resolve_bot_state_dir", ss.resolve_bot_state_dir)
    krk_live = ss.resolve_bot_state_dir("kraken", dry_run=False)
    krk_paper = ss.resolve_bot_state_dir("kraken", dry_run=True)
    assert krk_paper == os.path.join(krk_live, ".paper_state")
    assert os.path.isdir(krk_paper)

    t212_live = ss.resolve_bot_state_dir("t212", dry_run=False)
    t212_paper = ss.resolve_bot_state_dir("t212", dry_run=True)
    assert t212_paper == os.path.join(t212_live, ".paper_state")

    live_t212_file = t212_strat.state_path_for("SPCX_US_EQ", state_dir=t212_live)
    paper_t212_file = t212_strat.state_path_for("SPCX_US_EQ", state_dir=t212_paper)
    Path(live_t212_file).write_text(json.dumps({"cycle": 7, "qty": 12.5}), encoding="utf-8")

    t212_client = MagicMock()
    t212_inst = t212_strat.Strategy(
        t212_client,
        "SPCX_US_EQ",
        t212_strat.StratParams(
            currency="USD",
            entry_amount=100.0,
            entry_discount_pct=0.2,
            dca_amount=50.0,
            dca_drop_pct=2.0,
            check_minutes=2.0,
            takeprofit_pct=2.0,
            max_budget=500.0,
            max_dca_buys=5,
            validity="DAY",
            enable_takeprofit=True,
            order_ttl_min=15.0,
            stop_loss_pct=0.0,
        ),
        dry_run=True,
        fx_to_usd=1.0,
        state_dir=t212_paper,
    )
    assert t212_inst.state_file == paper_t212_file
    t212_inst.s["qty"] = 3.0
    t212_inst._save()
    assert os.path.exists(paper_t212_file)
    assert json.loads((tmp_path / "statedb" / "bots" / "t212" / os.path.basename(live_t212_file)).read_text(encoding="utf-8")) == {
        "cycle": 7,
        "qty": 12.5,
    }

    # xStock --trial cleanup targets only .paper_state, never live Kraken state
    live_krk_file = se.state_path_for("SPCXUSD", state_dir=krk_live)
    paper_krk_file = se.state_path_for("SPCXUSD", state_dir=krk_paper)
    assert paper_krk_file == se.state_path_for("SPCXUSD", state_dir=kxw.resolve_bot_state_dir("kraken", dry_run=True))
    assert paper_krk_file != live_krk_file

    # 2. G2: spot_engine._place increments monotonic intent_seq -> distinct client_order_ids for identical retries in same cycle
    monkeypatch.setattr(se, "notify", lambda **kwargs: None)
    ex = FakeExecutor()
    eng = _strategy(ex)
    assert eng._place("buy", 1.0, 60.0, kind="ENTRY") is True
    assert eng._place("buy", 1.0, 60.0, kind="ENTRY") is True
    sub_calls = [c for c in ex.calls if c[0] == "submit_order"]
    assert len(sub_calls) == 2
    assert sub_calls[0][-1] != sub_calls[1][-1]  # distinct client_order_ids (:seq-1 vs :seq-2)
    assert eng.s["intent_seq"] == 2
    eng._reset_cycle_state(
        ("realized_gross", "realized_net", "fees_total", "adopted", "ipo_matured", "ipo_peak", "ipo_trough", "intent_seq")
    )
    assert eng.s["intent_seq"] == 2

    # 3. G4: pricewatcher heartbeat detects dead cache_price_all.thread (actual CacheManagerInterface.periodic_sync attr)
    hb, core_dead = pw._build_pricewatcher_heartbeat_state(
        price_checker=SimpleNamespace(thread=SimpleNamespace(is_alive=lambda: True)),
        cache_price_all=SimpleNamespace(thread=SimpleNamespace(is_alive=lambda: False)),
    )
    assert hb["status"] == "error"
    assert core_dead is True
    assert "price_sync" in hb["dead_threads"]

    # 5. G5: tradeall retains order_id on transient cancel errors (timeout / connection closed) and drops only terminal already-gone
    resolved_ids: list[str] = []
    monkeypatch.setattr(tradeall, "_fire_order", MagicMock(return_value=None))
    monkeypatch.setattr(tradeall.order_retry, "get_accepted_order_ids_for_owner", MagicMock(return_value=[]))
    monkeypatch.setattr(tradeall.order_retry, "resolve_accepted_order", lambda _s, oid: resolved_ids.append(str(oid)))
    monkeypatch.setattr(tradeall.api, "cancel_expired_orders", MagicMock(return_value=None))
    monkeypatch.setattr(tradeall, "_provider_kw", lambda _s: {})

    def _cancel_stub(_sym: str, oid: str, **_kw):
        if oid == "OID_TIMEOUT":
            raise RuntimeError("HTTPSConnectionPool: Read timed out")
        if oid == "OID_CONN_CLOSED":
            raise RuntimeError("Remote end closed connection without response")
        if oid == "OID_GONE":
            raise RuntimeError("APIError(code=-2011): Unknown order sent.")
        if oid == "OID_FILLED":
            raise RuntimeError("filled")
        return True

    monkeypatch.setattr(tradeall.mkt, "cancel_order", _cancel_stub)
    tracked_oids = ["OID_TIMEOUT", "OID_CONN_CLOSED", "OID_GONE", "OID_FILLED"]
    tradeall.track_and_place_order("BUY", "BTCUSDC", 1, 50000.0, 50100.0, order_ids=tracked_oids)
    assert tracked_oids == ["OID_TIMEOUT", "OID_CONN_CLOSED"]
    assert resolved_ids == ["OID_GONE", "OID_FILLED"]

    # 6. G7: kraken_xstock_watch.resolve_ledger_alloc_price prioritizes target asset refid over earlier unrelated allocation
    class _FakeKrakenClient:
        def _private(self, method: str, params=None):
            assert method == "Ledgers"
            return {
                "ledger": {
                    "L1": {"subtype": "allocation", "asset": "ZUSD", "amount": "-500.0", "time": 1_700_000_100.0, "refid": "R_OTHER"},
                    "L2": {"subtype": "allocation", "asset": "NVDAX", "amount": "5.0", "time": 1_700_000_100.0, "refid": "R_OTHER"},
                    "L3": {"subtype": "allocation", "asset": "ZUSD", "amount": "-200.0", "time": 1_700_000_500.0, "refid": "R_TARGET"},
                    "L4": {"subtype": "allocation", "asset": "SPCXX", "amount": "2.0", "time": 1_700_000_500.0, "refid": "R_TARGET"},
                }
            }

    assert kxw.resolve_ledger_alloc_price(_FakeKrakenClient(), "SPCXX", 2.0) == pytest.approx(100.0)

    # 7. G8: parse_operator_regime_note_text default max_chars preserves multi-line notes >480 chars without mid-word truncation
    long_note = (
        "[CRYPTO]\n"
        + "Horizon: multi-day swing; actively deploy idle cash into constructive dips.\n"
        + "HYPEUSDC: hold multi-day through mild underwater pullbacks; exit only on 4h/1d breakdown.\n"
        + ("Macro context detail sentence with specific timing guidance. " * 7)
    )
    assert 520 < len(long_note) < 1100
    parsed_full = parse_operator_regime_note_text(long_note, mtime_ts=1_700_000_000.0, now_ts=1_700_000_010.0)
    assert parsed_full is not None
    assert not parsed_full["text"].endswith("...")
    assert "specific timing guidance." in parsed_full["text"]
    parsed_capped = parse_operator_regime_note_text(long_note, mtime_ts=1_700_000_000.0, now_ts=1_700_000_010.0, max_chars=80)
    assert parsed_capped is not None and parsed_capped["text"].endswith("...")


def test_wave_h_cross_venue_order_maps_audit_dup_and_preempt_cancel_merge(tmp_path, monkeypatch):
    """[WAVE-H] Regressions for cross-venue order-ID collisions across order_retry maps/owner/audit/dup-check
    and cancel-response partial-fill merge in order_lifecycle.preempt_lower_priority_open_orders."""
    import order_lifecycle
    import order_retry
    from providers.execution_audit import find_order_audit_record
    from providers.intent_execution import find_duplicate_ai_open_limit_order
    from providers.order_ohlc_utils import extract_remaining_qty

    # 1. Cross-venue order_id="42" isolation across get_accepted_order_ids_for_owner, get_accepted_order_maps,
    #    and single-pass resolve_tracked_order_owner
    q_path = str(tmp_path / "order_retry_wave_h.jsonl")
    monkeypatch.setattr(order_retry, "QUEUE_FILE", q_path)
    monkeypatch.setattr(order_retry, "resolve_queue_filepath", lambda p=None: q_path)
    seed = [
        {
            "id": "rec_bn_42",
            "symbol": "BTCUSDC",
            "provider_name": "binance",
            "side": "BUY",
            "lifecycle": "accepted",
            "order_id": "42",
            "prefix": "TA",
            "ttl_sec": 1800.0,
            "place_kwargs": {"client_order_id": "TA_OR_bn_42"},
            "qty": 0.01,
            "price": 50000.0,
            "created_at": 1.0,
        },
        {
            "id": "rec_hl_42",
            "symbol": "BTCUSDC",
            "provider_name": "hyperliquid",
            "side": "BUY",
            "lifecycle": "accepted",
            "order_id": "42",
            "prefix": "AI",
            "ttl_sec": 7200.0,
            "place_kwargs": {"client_order_id": "AI_hl_42"},
            "qty": 0.01,
            "price": 50000.0,
            "created_at": 2.0,
        },
        {
            "id": "rec_hl_ta_99",
            "symbol": "BTCUSDC",
            "provider_name": "hyperliquid",
            "side": "BUY",
            "lifecycle": "accepted",
            "order_id": "99",
            "prefix": "TA",
            "place_kwargs": {"client_order_id": "TA_OR_hl_99"},
            "qty": 0.01,
            "price": 50000.0,
            "created_at": 3.0,
        },
    ]
    with open(q_path, "w", encoding="utf-8") as fh:
        for r in seed:
            fh.write(json.dumps(r) + "\n")

    assert order_retry.get_accepted_order_ids_for_owner("BTCUSDC", "tradeall", provider_name="binance") == ["42"]
    assert order_retry.get_accepted_order_ids_for_owner("BTCUSDC", "tradeall", provider_name="hyperliquid") == ["99"]
    assert order_retry.get_accepted_order_ids_for_owner("BTCUSDC", "tradeall", provider_name=True) == []

    bn_ttl, bn_own, _ = order_retry.get_accepted_order_maps(provider_name="binance")
    hl_ttl, hl_own, _ = order_retry.get_accepted_order_maps(provider_name="hyperliquid")
    assert bn_ttl["42"] == pytest.approx(1800.0) and bn_own["42"] == "tradeall"
    assert hl_ttl["42"] == pytest.approx(7200.0) and hl_own["42"] == "ai_executor"

    # Single-pass unscoped map resolves exact venue owner via venue-scoped keys without extra disk reads
    shared_owner_map = order_retry.get_accepted_order_owner_map()
    assert order_retry.resolve_tracked_order_owner("42", "", provider_name="binance", accepted_owner_map=shared_owner_map) == "tradeall"
    assert order_retry.resolve_tracked_order_owner("42", "", provider_name="hyperliquid", accepted_owner_map=shared_owner_map) == "ai_executor"

    # 2. find_order_audit_record scopes by venue so Hyperliquid order 42 cannot shadow Binance order 42
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    audit_file = audit_dir / "execution_audit_2026-12-07.jsonl"
    audit_rows = [
        {"event": "submit_accepted", "ts": 1_796_600_000.0, "venue": "binance", "symbol": "BTCUSDC", "order_id": "42", "client_order_id": "TA_bn_42", "intent_id": "i_bn"},
        {"event": "submit_accepted", "ts": 1_796_600_010.0, "venue": "hyperliquid", "symbol": "BTCUSDC", "order_id": "42", "client_order_id": "AI_hl_42", "intent_id": "i_hl"},
    ]
    audit_file.write_text("\n".join(json.dumps(r) for r in audit_rows) + "\n", encoding="utf-8")
    bn_rec = find_order_audit_record("42", symbol="BTCUSDC", venue="binance", audit_dir=str(audit_dir))
    hl_rec = find_order_audit_record("42", symbol="BTCUSDC", venue="hyperliquid", audit_dir=str(audit_dir))
    assert bn_rec is not None and bn_rec["client_order_id"] == "TA_bn_42"
    assert hl_rec is not None and hl_rec["client_order_id"] == "AI_hl_42"

    # 3. find_duplicate_ai_open_limit_order scopes intent_notional_by_id by venue & symbol
    inst_dup = SimpleNamespace(
        symbol="BTCUSDC",
        provider_name="binance",
        open_orders=lambda: [
            {"orderId": "42", "clientOrderId": "AI_bn_42", "side": "BUY", "price": "50000", "origQty": "0.004", "executedQty": "0"}
        ],
    )
    hl_other_intent = [
        {
            "symbol": "BTCUSDC",
            "venue": "hyperliquid",
            "suggested_notional_usd": 1000.0,
            "clamped_notional_usd": 200.0,
            "execution_payload": {"orderId": "42"},
        }
    ]
    # Hyperliquid's order 42 ($1000 -> $200 clamp) must NOT make Binance order 42 ($200) match a $1000 Binance BUY
    assert (
        find_duplicate_ai_open_limit_order(
            inst_dup, "BUY", 50000.0, 1000.0, intents=hl_other_intent, require_notional_match=True
        )
        is None
    )

    # 4. preempt_lower_priority_open_orders overlays cancel-response partial fills before rollback capture
    inst_pre = SimpleNamespace(
        symbol="BTCUSDC",
        provider_name="binance",
        open_orders=lambda: [
            {"orderId": "BOT-1", "clientOrderId": "TO_bot_1", "side": "BUY", "price": "50000", "origQty": "0.01", "executedQty": "0.0"}
        ],
        cancel_order=lambda _oid: {"orderId": "BOT-1", "origQty": "0.01", "executedQty": "0.007", "status": "CANCELED"},
    )
    canceled_snaps: list[dict] = []
    cids = order_lifecycle.preempt_lower_priority_open_orders(
        inst_pre,
        "BTCUSDC",
        "BUY",
        "assetguardian",
        canceled_orders_out=canceled_snaps,
        log_fn=lambda _m: None,
    )
    assert cids == ["BOT-1"]
    assert len(canceled_snaps) == 1
    assert extract_remaining_qty(canceled_snaps[0]) == pytest.approx(0.003)



def test_wave_i_binance_cancel_payload_reaches_preempt_snapshot_through_real_facade(tmp_path, monkeypatch):
    """[WAVE-I] A partial fill between the open-order scan and the cancel must shrink the credited and restorable remainder.

    Runs the production chain (Instrument -> MarketApi -> BinanceProvider -> bapi.cancel_order) over a fake SDK client:
    a fake instrument that returns the cancel payload directly cannot see a facade that drops it.
    """
    import order_retry
    from binance_api import bapi
    from instrument import Instrument
    from order_guard import compute_symbol_risk_budget
    from order_lifecycle import extract_order_restore_params
    from providers.binance_provider import BinanceProvider
    from providers.intent_execution import cancel_existing_ai_open_orders
    from providers.market_api import MarketApi
    from providers.order_ohlc_utils import extract_remaining_qty

    q_path = str(tmp_path / "order_retry_wave_i.jsonl")
    monkeypatch.setattr(order_retry, "QUEUE_FILE", q_path)
    monkeypatch.setattr(order_retry, "resolve_queue_filepath", lambda p=None: q_path)
    cdb = tmp_path / "cachedb"
    (cdb / "orders").mkdir(parents=True)
    monkeypatch.setenv("MPTRADE_CACHEDB_DIR", str(cdb))

    class _FakeSdk:
        """Binance REST shapes: a resting 300 USD bid at scan time, 200 USD of it filled before the cancel lands."""

        def get_open_orders(self, symbol=None):
            return [{
                "symbol": "BTCUSDC", "orderId": 777, "clientOrderId": "AI_wave_i", "side": "BUY", "type": "LIMIT",
                "price": "50000.00", "origQty": "0.00600000", "executedQty": "0.00000000", "status": "NEW",
                "time": 1796600000000,
            }]

        def cancel_order(self, symbol=None, orderId=None):
            return {
                "symbol": symbol, "orderId": orderId, "origClientOrderId": "AI_wave_i", "clientOrderId": "cancel_1",
                "price": "50000.00", "origQty": "0.00600000", "executedQty": "0.00400000", "status": "CANCELED",
                "side": "BUY",
            }

    monkeypatch.setattr(bapi, "client", _FakeSdk())
    provider = BinanceProvider()
    api = MarketApi([provider])
    inst = Instrument("btc", "BTCUSDC", "binance", api=api)

    # Each layer hands the venue payload up instead of collapsing it to True / None.
    assert bapi.cancel_order("BTCUSDC", 777)["executedQty"] == "0.00400000"
    assert provider.cancel_order("BTCUSDC", "777")["executedQty"] == "0.00400000"
    assert api.cancel_order("BTCUSDC", "777", provider_name="binance")["executedQty"] == "0.00400000"

    snaps: list[dict] = []
    canceled = cancel_existing_ai_open_orders(inst, "BUY", known_ai_order_ids={"777"}, canceled_orders_out=snaps)
    assert canceled == ["777"] and len(snaps) == 1
    assert extract_remaining_qty(snaps[0]) == pytest.approx(0.002)  # 100 USD left, not the 300 USD the scan saw
    assert extract_order_restore_params(snaps[0])["qty"] == pytest.approx(0.002)  # a rollback restores the true remainder

    # Budget 5100 USD with 5200 USD already bought (the 200 USD partial included): only the canceled 100 USD is reusable.
    fills = [{"side": "BUY", "price": 50000.0, "qty": 0.1}, {"side": "BUY", "price": 50000.0, "qty": 0.004}]
    budget = compute_symbol_risk_budget(fills, [], 50000.0, 17000.0, 30.0, replaced_buys=snaps)
    assert budget["used_usd"] == pytest.approx(5200.0)
    assert budget["left_usd"] == pytest.approx(100.0)

    # An adapter without a payload (non-dict response) keeps the facade contract: None, never a bare truthy value.
    quiet_prov = MagicMock()
    quiet_prov.name = "kraken"
    quiet_prov.supports_symbol.return_value = True
    quiet_prov.reconciliation_capabilities.return_value = provider.reconciliation_capabilities()
    quiet_prov.cancel_order.return_value = True
    assert MarketApi([quiet_prov]).cancel_order("HYPEUSD", "OABC-1", provider_name="kraken") is None


def test_terminal_idempotent_cancel_zeros_credit_and_rollback_on_kraken_t212_and_assetguardian(
    tmp_path, monkeypatch
):
    """Already-terminal idempotent cancels on Kraken/T212 must zero remaining qty, and AssetGuardian must merge cancel payloads."""
    import assetguardian as ag
    import order_retry
    from instrument import Instrument
    from order_guard import compute_symbol_risk_budget
    from order_lifecycle import extract_order_restore_params
    from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
    from providers.intent_execution import cancel_existing_ai_open_orders
    from providers.kraken_provider import KrakenProvider
    from providers.market_api import MarketApi
    from providers.order_ohlc_utils import extract_remaining_qty
    from providers.t212_provider import T212Provider

    q_path = str(tmp_path / "order_retry_cancel_zero.jsonl")
    monkeypatch.setattr(order_retry, "QUEUE_FILE", q_path)
    monkeypatch.setattr(order_retry, "resolve_queue_filepath", lambda p=None: q_path)
    cdb = tmp_path / "cachedb"
    (cdb / "orders").mkdir(parents=True)
    monkeypatch.setenv("MPTRADE_CACHEDB_DIR", str(cdb))

    # 1. Kraken: order fills during the 5s OpenOrders cache window -> CancelOrder raises Unknown order.
    class _FakeKrakenClient:
        def __init__(self):
            self.cancel_exc = None

        def open_orders(self):
            return {
                "O-KRK-1": {
                    "status": "open",
                    "vol": "6.0",
                    "vol_exec": "0.0",
                    "cl_ord_id": "AI_krk_1",
                    "descr": {"pair": "HYPEUSD", "type": "buy", "price": "50.0"},
                }
            }

        def cancel_order(self, txid):
            if self.cancel_exc is not None:
                raise self.cancel_exc
            return {"count": 1}

    krk_cli = _FakeKrakenClient()
    krk_prov = KrakenProvider(client=krk_cli)
    monkeypatch.setattr(krk_prov, "_invalidate_fills_cache", lambda _sym: None)
    assert krk_prov.cancel_order("HYPEUSD", "O-KRK-1") is None

    krk_cli.cancel_exc = RuntimeError("EOrder:Unknown order")
    krk_api = MarketApi([krk_prov])
    krk_inst = Instrument("hype", "HYPEUSD", "Kraken", api=krk_api)
    krk_snaps: list[dict] = []
    krk_canceled = cancel_existing_ai_open_orders(
        krk_inst, "BUY", known_ai_order_ids={"O-KRK-1"}, canceled_orders_out=krk_snaps
    )
    assert krk_canceled == ["O-KRK-1"] and len(krk_snaps) == 1
    assert extract_remaining_qty(krk_snaps[0]) == pytest.approx(0.0)
    assert extract_order_restore_params(krk_snaps[0])["qty"] == pytest.approx(0.0)
    assert AutonomousIntentGateway._sum_canceled_buy_quote(krk_snaps) == pytest.approx(0.0)
    fills = [{"side": "BUY", "price": 50.0, "qty": 100.0}, {"side": "BUY", "price": 50.0, "qty": 6.0}]
    budget = compute_symbol_risk_budget(fills, [], 50.0, 17000.0, 30.0, replaced_buys=krk_snaps)
    assert budget["replaced_usd"] == pytest.approx(0.0)
    assert budget["left_usd"] == pytest.approx(0.0)

    # 2. T212: order fills during the 6s _ord_cache window -> DELETE returns 404, order_status confirms FILLED.
    class _FakeT212Client:
        def __init__(self):
            self.cancel_ok = True

        def list_active_orders(self):
            return [{
                "id": 9101,
                "ticker": "NVDA_US_EQ",
                "quantity": 2.0,
                "filledQuantity": 0.0,
                "limitPrice": 150.0,
                "status": "NEW",
                "type": "LIMIT",
            }]

        def cancel_order(self, order_id):
            return self.cancel_ok

        def get_order_status(self, order_id):
            return {
                "id": 9101,
                "ticker": "NVDA_US_EQ",
                "status": "FILLED",
                "quantity": 2.0,
                "filledQuantity": 2.0,
                "filledValue": 300.0,
                "currency": "USD",
            }

    t212_cli = _FakeT212Client()
    t212_prov = T212Provider(client=t212_cli, live_enabled=True)
    monkeypatch.setattr(t212_prov, "_invalidate_fills_cache", lambda _sym: None)
    monkeypatch.setattr(t212_prov, "_invalidate_fills_cache_on_terminal_order", lambda *_a, **_kw: None)
    assert t212_prov.cancel_order("NVDA_US_EQ", "9101") is None

    t212_cli.cancel_ok = False
    t212_api = MarketApi([t212_prov])
    t212_inst = Instrument("nvda", "NVDA_US_EQ", "T212", api=t212_api)
    t212_snaps: list[dict] = []
    t212_canceled = cancel_existing_ai_open_orders(
        t212_inst, "BUY", known_ai_order_ids={"9101"}, canceled_orders_out=t212_snaps
    )
    assert t212_canceled == ["9101"] and len(t212_snaps) == 1
    assert extract_remaining_qty(t212_snaps[0]) == pytest.approx(0.0)
    assert extract_order_restore_params(t212_snaps[0])["qty"] == pytest.approx(0.0)
    assert AutonomousIntentGateway._sum_canceled_buy_quote(t212_snaps) == pytest.approx(0.0)

    # 3. AssetGuardian._resolve_blocking_sell_orders merges cancel payloads into canceled_orders_out.
    rtrade_sell_partial = {
        "orderId": "AG-1",
        "clientOrderId": "RT_sell_1",
        "side": "SELL",
        "price": "100.0",
        "origQty": "1.0",
        "executedQty": "0.0",
    }
    rtrade_sell_filled = {
        "orderId": "AG-2",
        "clientOrderId": "RT_sell_2",
        "side": "SELL",
        "price": "100.0",
        "origQty": "1.0",
        "executedQty": "0.0",
    }
    monkeypatch.setattr(ag, "_rtrade_sell_block_since", {"BTCUSDC": 0.0})
    monkeypatch.setattr(ag, "_resolve_order_owner_map", lambda _orders: {})
    monkeypatch.setattr(ag, "_provider_name_for", lambda _sym: "binance")
    monkeypatch.setattr(ag, "resolve_accepted_order", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        ag.mkt,
        "cancel_order",
        lambda _sym, oid, **_kw: (
            {"orderId": oid, "origQty": "1.0", "executedQty": "0.7", "status": "CANCELED"}
            if oid == "AG-1"
            else {"remainingQty": 0.0}
        ),
    )
    ag_snaps: list[dict] = []
    rem = ag._resolve_blocking_sell_orders(
        "BTCUSDC", [rtrade_sell_partial, rtrade_sell_filled], canceled_orders_out=ag_snaps
    )
    assert rem == [] and len(ag_snaps) == 2
    assert extract_remaining_qty(ag_snaps[0]) == pytest.approx(0.3)
    assert extract_order_restore_params(ag_snaps[0])["qty"] == pytest.approx(0.3)
    assert extract_remaining_qty(ag_snaps[1]) == pytest.approx(0.0)
    assert extract_order_restore_params(ag_snaps[1])["qty"] == pytest.approx(0.0)
