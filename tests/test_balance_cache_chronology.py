"""Per-asset chronology regressions for ``cache_balance_<venue>.json`` (write + read).

Covers the two verified balance-cache races:
1. A USDC-only WS balance event advances the venue-wide ``verified_ts``, masking a stale BTC
   observation from the collector's freshness gate -> read-side per-asset age filter with REST fallback.
2. A full REST snapshot observed before a newer WS delta must not clobber the newer per-asset
   balance, and ``verified_ts`` must never regress -> write-side per-asset chronology.

Nominal full-snapshot semantics (wholesale refresh + sold-out ghost removal) are preserved, and
the zero-REST cache-first invariant survives when every asset is genuinely fresh.
"""

import json
from types import SimpleNamespace

import pytest


def test_late_rest_full_snapshot_keeps_newer_ws_balance_and_verified_ts(tmp_path):
    """REST observed at t0 (USDC 300) arrives after a t0+2 WS delta (USDC 500): newer wins, no ts regression."""
    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (300.0, 0.0), "BTC": (1.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    prod_mgr = CacheBalanceManager(60, None, str(bal_path), read_only=False, venue="binance")
    assert prod_mgr.apply_ws_balance_updates({"USDC": {"free": 500.0, "locked": 0.0}}, event_ts=t0 + 2.0) is True
    assert prod_mgr.get_balance("USDC")["free"] == pytest.approx(500.0)

    # Late REST response carries its observation time (t0), not its arrival time.
    out = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (300.0, 0.0), "BTC": (1.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    assert out["items"]["USDC"]["free"] == pytest.approx(500.0)
    assert out["items"]["USDC"]["ts"] == pytest.approx(t0 + 2.0)
    assert out["items"]["BTC"]["free"] == pytest.approx(1.0)
    assert out["verified_ts"] == pytest.approx(t0 + 2.0)
    disk = json.loads(bal_path.read_text(encoding="utf-8"))
    assert disk["items"]["USDC"]["free"] == pytest.approx(500.0)
    assert disk["verified_ts"] == pytest.approx(t0 + 2.0)


def test_newer_full_snapshot_replaces_values_and_drops_sold_out_ghosts(tmp_path):
    """Nominal path unchanged: a chronologically newer full snapshot refreshes values and removes absent assets."""
    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (500.0, 100.0), "HYPE": (8.0, 2.0), "GHOST": (1.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    out = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (400.0, 0.0), "HYPE": (9.0, 1.0)},
        venue="binance",
        now_s=t0 + 60.0,
        verified_ts=t0 + 60.0,
    )
    assert "GHOST" not in out["items"]
    assert out["items"]["USDC"]["free"] == pytest.approx(400.0)
    assert out["items"]["USDC"]["ts"] == pytest.approx(t0 + 60.0)
    assert out["items"]["HYPE"]["free"] == pytest.approx(9.0)
    assert out["verified_ts"] == pytest.approx(t0 + 60.0)

    # Idempotent replay of the identical snapshot leaves the document byte-identical.
    mtime_before = bal_path.stat().st_mtime_ns
    out_replay = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (400.0, 0.0), "HYPE": (9.0, 1.0)},
        venue="binance",
        now_s=t0 + 60.0,
        verified_ts=t0 + 60.0,
    )
    assert out_replay == out
    assert bal_path.stat().st_mtime_ns == mtime_before


def test_full_snapshot_keeps_absent_asset_observed_newer_than_snapshot(tmp_path):
    """Ghost removal is chronological: an asset added by WS after the REST observation survives the late snapshot."""
    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"BTC": (1.0, 0.0), "USDC": (300.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    prod_mgr = CacheBalanceManager(60, None, str(bal_path), read_only=False, venue="binance")
    assert prod_mgr.apply_ws_balance_updates({"XRP": {"free": 25.0, "locked": 0.0}}, event_ts=t0 + 1.0) is True

    # Late full snapshot observed at t0 omits XRP (bought at t0+1): XRP must survive.
    out_late = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"BTC": (1.0, 0.0), "USDC": (300.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    assert out_late["items"]["XRP"]["free"] == pytest.approx(25.0)
    assert out_late["items"]["XRP"]["ts"] == pytest.approx(t0 + 1.0)
    assert out_late["verified_ts"] == pytest.approx(t0 + 1.0)

    # A genuinely newer full snapshot still removes the disappeared asset.
    out_new = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"BTC": (1.0, 0.0), "USDC": (300.0, 0.0)},
        venue="binance",
        now_s=t0 + 5.0,
        verified_ts=t0 + 5.0,
    )
    assert "XRP" not in out_new["items"]
    assert out_new["verified_ts"] == pytest.approx(t0 + 5.0)


def test_full_snapshot_drops_absent_asset_with_corrupt_far_future_ts(tmp_path):
    """Ghost cleanup distrusts far-future per-asset ts (no canonical writer can produce one): fail-closed drop.
    Far-future is judged against the arrival clock, so the poison is dated past the real now."""
    import time

    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME
    from state_io import atomic_write_json

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"BTC": (1.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    # Inject a corrupt far-future observation the canonical writer would have clamped.
    doc = json.loads(bal_path.read_text(encoding="utf-8"))
    doc["items"]["POISON"] = {"free": 999.0, "locked": 0.0, "ts": time.time() + 9999.0}
    atomic_write_json(str(bal_path), doc)

    out = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"BTC": (2.0, 0.0)},
        venue="binance",
        now_s=t0 + 60.0,
        verified_ts=t0 + 60.0,
    )
    assert "POISON" not in out["items"]
    assert out["items"]["BTC"]["free"] == pytest.approx(2.0)
    assert out["verified_ts"] == pytest.approx(t0 + 60.0)


def test_delayed_rest_full_snapshot_keeps_newer_ws_balance_beyond_60s(tmp_path):
    """A REST response delayed 61s past a newer WS delta must not replace it (22 Dec 2026 audit, P2).

    The snapshot carries its request time; the newer per-asset observation is legitimate, not a corrupt
    far-future stamp, so the distrust boundary is the arrival clock, not the snapshot's observation time.
    """
    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (300.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    prod_mgr = CacheBalanceManager(60, None, str(bal_path), read_only=False, venue="binance")
    # The WS delta lands 61s after the REST request started, while the fetch is still in flight.
    assert prod_mgr.apply_ws_balance_updates({"USDC": {"free": 500.0, "locked": 0.0}}, event_ts=t0 + 61.0) is True
    out = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (300.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    assert out["items"]["USDC"]["free"] == pytest.approx(500.0)
    assert out["items"]["USDC"]["ts"] == pytest.approx(t0 + 61.0)
    assert out["verified_ts"] == pytest.approx(t0 + 61.0)


def test_older_ws_event_cannot_resurrect_asset_dropped_by_full_snapshot(tmp_path):
    """A sold-out asset stays gone: a WS delta older than the full verification that dropped it must not
    reintroduce it (22 Dec 2026 audit, P2). A newer observation still can (a buy after the snapshot)."""
    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (500.0, 0.0), "XRP": (3.0, 0.0)},
        venue="binance",
        now_s=t0 - 10.0,
        verified_ts=t0 - 10.0,
    )
    # The full snapshot at t0 sells XRP out: the ghost is removed and its absence verified at t0.
    out = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (800.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    assert "XRP" not in out["items"]
    assert out["full_verified_ts"] == pytest.approx(t0)

    prod_mgr = CacheBalanceManager(60, None, str(bal_path), read_only=False, venue="binance")
    # A WS delta delayed past the snapshot (observed 1s before it) cannot resurrect the sold-out asset.
    assert prod_mgr.apply_ws_balance_updates({"XRP": {"free": 3.0, "locked": 0.0}}, event_ts=t0 - 1.0) is True
    out_late = CacheBalanceManager.read_venue_balances_snapshot(str(bal_path))[0]
    assert "XRP" not in out_late
    # A partial refresh does not advance the full-verification tombstone; a newer full snapshot does.
    assert CacheBalanceManager.read_venue_balances_snapshot(str(bal_path))[1] == pytest.approx(t0)
    assert prod_mgr.apply_ws_balance_updates({"XRP": {"free": 4.0, "locked": 0.0}}, event_ts=t0 + 1.0) is True
    out_new = CacheBalanceManager.read_venue_balances_snapshot(str(bal_path))[0]
    assert out_new["XRP"]["free"] == pytest.approx(4.0)


def test_partial_refresh_older_per_asset_ts_still_skipped(tmp_path):
    """Existing partial-merge chronology guard is unchanged by the full-snapshot extension."""
    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (500.0, 0.0)},
        venue="binance",
        now_s=t0,
        verified_ts=t0,
    )
    out = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": {"free": 300.0, "locked": 0.0, "ts": t0 - 5.0}},
        venue="binance",
        now_s=t0 - 5.0,
        verified_ts=None,
    )
    assert out["items"]["USDC"]["free"] == pytest.approx(500.0)
    assert out["items"]["USDC"]["ts"] == pytest.approx(t0)
    assert out["verified_ts"] == pytest.approx(t0)


def test_kraken_mixed_case_xstock_chronology_symmetry(tmp_path):
    """Same race on Kraken with mixed-case tokenized xStock keys: canonical casing and chronology preserved."""
    from cacheaccount import CacheBalanceManager
    from cachepaths import CACHE_KRAKEN_BALANCE_FILENAME

    t0 = 1_795_900_000.0
    bal_path = tmp_path / "orders" / CACHE_KRAKEN_BALANCE_FILENAME
    bal_path.parent.mkdir(parents=True)
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (300.0, 0.0), "SPCXx": (1.0, 2.0)},
        venue="kraken",
        now_s=t0,
        verified_ts=t0,
    )
    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": {"free": 500.0, "locked": 0.0, "ts": t0 + 2.0}},
        venue="kraken",
        now_s=t0 + 2.0,
        verified_ts=None,
        advance_verified_ts=True,
    )
    out = CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"USDC": (300.0, 0.0), "SPCXx": (1.0, 2.0)},
        venue="kraken",
        now_s=t0,
        verified_ts=t0,
    )
    assert out["items"]["USDC"]["free"] == pytest.approx(500.0)
    assert out["items"]["SPCXx"]["free"] == pytest.approx(1.0)
    assert out["items"]["SPCXx"]["locked"] == pytest.approx(2.0)
    assert out["verified_ts"] == pytest.approx(t0 + 2.0)


def test_filter_fresh_balance_observations_per_asset_age():
    """Read-side helper: per-asset age ceiling, fail-closed on missing/future timestamps, inclusive boundary."""
    from providers.portfolio_valuation import BalanceObservation, filter_fresh_balance_observations

    now_s = 1_795_900_000.0
    obs = {
        ("binance", "BTC"): BalanceObservation(free=1.0, ts=now_s - 271.0, priority=3),
        ("binance", "USDC"): BalanceObservation(free=500.0, ts=now_s - 5.0, priority=3),
        ("binance", "LEGACY"): BalanceObservation(free=9.0, ts=None, priority=3),
        ("binance", "FUTURE"): BalanceObservation(free=9.0, ts=now_s + 10.0, priority=3),
        ("binance", "EDGE"): BalanceObservation(free=9.0, ts=now_s - 150.0, priority=3),
    }
    out = filter_fresh_balance_observations(obs, now_ts=now_s, max_age_sec=150.0)
    assert set(out) == {("binance", "USDC"), ("binance", "EDGE")}


def test_collector_rejects_stale_btc_masked_by_usdc_ws_freshness(tmp_path):
    """End-to-end: USDC-only WS keeps the venue gate fresh, but 271s-old BTC must fall back to REST (150s ceiling)."""
    from cacheaccount import CacheBalanceManager, CacheOrderOpenManager
    from cachepaths import CACHE_BINANCE_BALANCE_FILENAME, CACHE_BINANCE_ORDER_OPEN_FILENAME
    from intelligence.sentiment.collectors.portfolio_collector import TradablePositionsAndOrdersCollector
    from providers.base import MarketDataProvider

    cdb = tmp_path / "cachedb"
    (cdb / "orders").mkdir(parents=True)
    (cdb / "state").mkdir(parents=True)
    now_s = 1_795_900_000.0
    bal_path = cdb / "orders" / CACHE_BINANCE_BALANCE_FILENAME
    open_path = cdb / "orders" / CACHE_BINANCE_ORDER_OPEN_FILENAME

    CacheBalanceManager.replace_venue_balances_snapshot(
        str(bal_path),
        {"BTC": (0.25, 0.0), "USDC": (1000.0, 0.0)},
        venue="binance",
        now_s=now_s - 271.0,
        verified_ts=now_s - 271.0,
    )
    CacheOrderOpenManager.replace_venue_open_orders_snapshot(
        str(open_path),
        {"BTCUSDC": []},
        now_ms=int((now_s - 10.0) * 1000),
        verified_ts=now_s - 10.0,
    )
    prod_mgr = CacheBalanceManager(60, None, str(bal_path), read_only=False, venue="binance")
    assert prod_mgr.apply_ws_balance_updates({"USDC": {"free": 1500.0, "locked": 0.0}}, event_ts=now_s - 5.0) is True

    rest_calls = {"balance": 0}

    class _CountingProvider(MarketDataProvider):
        name = "binance"

        def supports_symbol(self, symbol: str) -> bool:
            return True

        def get_current_price(self, symbol: str) -> float:
            return 60000.0

        def get_klines(self, symbol: str, interval: str, limit: int = 100):
            return []

        def free_balance(self, asset: str) -> float:
            rest_calls["balance"] += 1
            return 0.5 if asset.upper() == "BTC" else 1500.0

        def free_and_locked_balance(self, asset: str) -> tuple[float, float]:
            rest_calls["balance"] += 1
            return (0.5, 0.0) if asset.upper() == "BTC" else (1500.0, 0.0)

        def open_orders(self, symbol: str) -> list[dict]:
            return []

    prov = _CountingProvider()
    fake_inst = SimpleNamespace(
        symbol="BTCUSDC",
        base="BTC",
        quote="USDC",
        provider_name="binance",
        _provider=prov,
        params={},
        open_orders=lambda: prov.open_orders("BTCUSDC"),
    )
    collect_kwargs = dict(
        inst_map={"BIN_BTC": fake_inst},
        prices_and_trends={"BTCUSDC": {"price": 60000.0, "trend": 0, "growth_coefficient": 0.0}},
        allow_network=True,
        persist=False,
        now_ts=now_s,
    )
    tpos, _oorders, _vcash, _ = TradablePositionsAndOrdersCollector(start_sync=False).collect(str(cdb), **collect_kwargs)
    # Only the stale BTC asset fell back to REST; the fresh USDC observation stayed cache-first.
    assert rest_calls["balance"] == 1
    assert tpos[0]["free_base"] == pytest.approx(0.5)

    # Control: once BTC is also WS-refreshed, the zero-REST cache-first invariant holds again.
    assert prod_mgr.apply_ws_balance_updates({"BTC": {"free": 0.25, "locked": 0.0}}, event_ts=now_s - 5.0) is True
    rest_calls["balance"] = 0
    tpos2, _oorders2, _vcash2, _ = TradablePositionsAndOrdersCollector(start_sync=False).collect(str(cdb), **collect_kwargs)
    assert rest_calls["balance"] == 0
    assert tpos2[0]["free_base"] == pytest.approx(0.25)
