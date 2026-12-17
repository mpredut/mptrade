"""Per-symbol exposure cap for bot BUYs (order_guard.symbol_cap_qty, Instrument._apply_symbol_cap)."""
from types import SimpleNamespace

import pytest

import instrument as instrument_mod
import order_guard
import order_retry
from order_executor.models import RefusalDisposition
from order_executor.policy import classify_refusal_disposition

LOTS = [[1000.0, 2.0, "tradeall", {}], [500.0, 1.0, "assetguardian", {}]]  # 2,500 USD at cost


def test_symbol_cap_qty_leaves_what_fits_under_the_cap():
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 5000.0, 17000.0, 20.0) == pytest.approx(900.0)
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 400.0, 17000.0, 20.0) == pytest.approx(400.0)
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 400.0, 10000.0, 20.0) == 0.0
    assert order_guard.symbol_cap_qty([], 2.0, 5000.0, 17000.0, 20.0) == pytest.approx(1700.0)


def test_symbol_cap_qty_raises_without_nav():
    with pytest.raises(ValueError):
        order_guard.symbol_cap_qty(LOTS, 1.0, 400.0, None, 20.0)


def test_symbol_cap_cfg_reads_the_live_config(real_symbol_cap_cfg):
    assert real_symbol_cap_cfg("tradeall") == pytest.approx(20.0)
    assert real_symbol_cap_cfg("assetguardian") == pytest.approx(20.0)
    for module in ("ai_executor", "rtrade", "vexecutor"):
        assert real_symbol_cap_cfg(module) is None


@pytest.fixture
def capped_instrument(monkeypatch):
    monkeypatch.setattr(order_guard, "symbol_cap_cfg", lambda module: None if module == "ai_executor" else 20.0)
    monkeypatch.setattr(instrument_mod, "load_live_nav_point", lambda workspace_dir: {"nav_usd": 17000.0})
    monkeypatch.setattr(instrument_mod, "round_provider_qty", lambda provider, symbol, qty: float(int(qty)))
    monkeypatch.setattr(
        instrument_mod, "check_order_filter_refusal",
        lambda provider, symbol, side, price, qty, **kw: "below_min_notional" if qty * price < 10.0 else None,
    )
    inst = instrument_mod.Instrument.__new__(instrument_mod.Instrument)
    inst.symbol, inst._provider = "ARBUSDC", SimpleNamespace(
        name="binance", min_order_notional=lambda symbol, **kw: 5.0,
    )
    inst.open_lots = lambda side: LOTS
    inst.held_base_qty = lambda: (1200.0, 300.0)
    return inst


def _ctx(qty, module="tradeall"):
    return SimpleNamespace(caller_module=module, quantity_price=1.0, qty=qty, is_market=False,
                           enforce_business_minimum=True, reason=None, retry_unlock=None)


def test_bot_buy_is_cut_to_the_cap(capped_instrument):
    ctx = _ctx(5000.0)
    assert capped_instrument._apply_symbol_cap(ctx) is True
    assert ctx.qty == pytest.approx(900.0) and ctx.reason is None


def test_bot_buy_under_the_cap_is_untouched(capped_instrument):
    ctx = _ctx(400.0)
    assert capped_instrument._apply_symbol_cap(ctx) is True and ctx.qty == 400.0


def test_bot_buy_is_refused_when_the_cap_leaves_dust(capped_instrument, monkeypatch):
    monkeypatch.setattr(instrument_mod, "load_live_nav_point", lambda workspace_dir: {"nav_usd": 12525.0})
    ctx = _ctx(5000.0)
    assert capped_instrument._apply_symbol_cap(ctx) is False
    assert ctx.reason == "symbol_cap" and ctx.qty == 5000.0
    # The dust refusal at NAV 12,525 must still bind at 12,525 (includes min notional / live NAV floor).
    assert ctx.retry_unlock == {"held_qty": 1500.0, "nav_needed": pytest.approx(12525.0)}
    assert order_retry.cap_still_binds(ctx.retry_unlock, 1500.0, 12525.0) is True

    # A provider exposing a higher business minimum (e.g. $15) lifts nav_needed to (2500 + 15) / 20% = 12,575.
    capped_instrument._provider.min_order_notional = lambda symbol, **kw: 15.0
    ctx2 = _ctx(5000.0)
    assert capped_instrument._apply_symbol_cap(ctx2) is False
    assert ctx2.retry_unlock == {"held_qty": 1500.0, "nav_needed": pytest.approx(12575.0)}
    assert order_retry.cap_still_binds(ctx2.retry_unlock, 1500.0, 12550.0) is True
    assert order_retry.cap_still_binds(ctx2.retry_unlock, 1500.0, 12580.0) is False


def test_bot_buy_records_cap_zero_when_cap_pct_is_zero(capped_instrument, monkeypatch):
    monkeypatch.setattr(order_guard, "symbol_cap_cfg", lambda module: 0.0)
    ctx = _ctx(5000.0)
    assert capped_instrument._apply_symbol_cap(ctx) is False
    assert ctx.reason == "symbol_cap"
    assert ctx.retry_unlock == {"cap_zero": True}
    assert order_retry.cap_still_binds(ctx.retry_unlock, 1500.0, 1_000_000.0) is True


def test_symbol_cap_refusal_is_a_queued_deferral():
    assert order_retry._is_consolidated_deferral_reason("symbol_cap")
    assert classify_refusal_disposition("symbol_cap") == RefusalDisposition.RETRY_TRANSIENT


def test_symbol_cap_nav_needed_is_the_nav_where_the_lots_fit():
    assert order_guard.symbol_cap_nav_needed(LOTS, 20.0) == pytest.approx(12500.0)
    assert order_guard.symbol_cap_nav_needed(LOTS, 20.0, 15.0) == pytest.approx(12575.0)
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 5000.0, 12500.0, 20.0) == 0.0
    assert order_guard.symbol_cap_qty(LOTS, 1.0, 5000.0, 12505.0, 20.0) > 0.0


UNLOCK = {"held_qty": 1500.0, "nav_needed": 12500.0}


def test_cap_still_binds_until_a_fill_or_the_nav_frees_room():
    assert order_retry.cap_still_binds(UNLOCK, 1500.0, 12000.0) is True
    assert order_retry.cap_still_binds(UNLOCK, 1500.0, 12500.0) is True    # exact boundary leaves zero room
    assert order_retry.cap_still_binds(UNLOCK, 1500.0, 12501.0) is False   # NAV rose past the cap floor
    assert order_retry.cap_still_binds(UNLOCK, 1400.0, 12000.0) is False   # a fill changed the holding
    # IEEE-754 ULP drift from shifting free <-> locked does not trigger a false retry.
    ulp_unlock = {"held_qty": 1200.1 + 300.2, "nav_needed": 12500.0}
    assert order_retry.cap_still_binds(ulp_unlock, 1500.3, 12000.0) is True
    assert order_retry.cap_still_binds({"cap_zero": True}, 0.0, 100000.0) is True
    assert order_retry.cap_still_binds(UNLOCK, None, 12000.0) is False     # unknown input: place() decides
    assert order_retry.cap_still_binds(UNLOCK, 1500.0, None) is False
    assert order_retry.cap_still_binds({}, 1500.0, 12000.0) is False


def test_pending_cap_unlock_reads_only_a_pending_cap_refusal():
    rec = {"lifecycle": "submit_pending", "last_failure_reason": "symbol_cap", "retry_unlock": UNLOCK}
    assert order_retry.pending_cap_unlock(rec) == UNLOCK
    assert order_retry.pending_cap_unlock({**rec, "submission_state": "unknown"}) is None
    assert order_retry.pending_cap_unlock({**rec, "last_failure_reason": "profit_guard"}) is None
    assert order_retry.pending_cap_unlock({**rec, "lifecycle": "accepted"}) is None
    assert order_retry.pending_cap_unlock({k: v for k, v in rec.items() if k != "retry_unlock"}) is None
    assert order_retry.pending_cap_unlock(None) is None


def test_queue_keeps_the_unlock_of_the_last_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(order_retry, "QUEUE_FILE", str(tmp_path / "q.jsonl"))
    monkeypatch.setattr(order_retry, "LOCK_FILE", str(tmp_path / "q.lock"))
    monkeypatch.setattr(order_retry, "RETRY_ENABLED", True)
    monkeypatch.setattr(order_retry, "RETRY_DEDUP", False)
    order_retry.rewrite([])
    rid = order_retry.enqueue("ARBUSDC", "BUY", 677.6, {"owner": "tradeall"}, requested_price=0.0985,
                              failure_reason="symbol_cap", provider_name="binance", now=1000.0,
                              submission_state="refused", unlock=UNLOCK)
    assert order_retry.get(rid)["retry_unlock"] == UNLOCK

    moved = {"held_qty": 1400.0, "nav_needed": 11000.0}
    claimed = order_retry.claim([rid], 1400.0)
    order_retry.complete_claim(claimed[0], "failure", 1400.0, failure_reason="symbol_cap",
                               submission_state="refused", unlock=moved)
    assert order_retry.get(rid)["retry_unlock"] == moved

    claimed = order_retry.claim([rid], 1800.0)
    order_retry.complete_claim(claimed[0], "failure", 1800.0, failure_reason="profit_guard",
                               submission_state="refused")
    assert "retry_unlock" not in order_retry.get(rid)

    # complete_claim("deferred") stays strictly reserved for non-failure deferrals.
    claimed2 = order_retry.claim([rid], 2200.0)
    with pytest.raises(ValueError, match="invalid non-failure deferral reason"):
        order_retry.complete_claim(claimed2[0], "deferred", 2200.0, failure_reason="symbol_cap", unlock=UNLOCK)
    order_retry.complete_claim(claimed2[0], "release", 2200.0)


def test_portfolio_collector_filters_symbol_cap_blocked_retry(tmp_path):
    import json
    from intelligence.sentiment.collectors.portfolio_collector import BotRuntimeStatesCollector

    now_s = 1_700_000_000.0
    rec = {
        "id": "cap1", "provider_name": "binance", "symbol": "ARBUSDC", "side": "BUY",
        "qty": 677.6, "requested_price": 0.0985, "kind": "trend_signal",
        "place_kwargs": {"module": "tradeall"}, "created_ts": now_s - 60.0,
        "ttl_started_ts": now_s - 60.0, "attempts": 0, "lifecycle": "submit_pending",
        "submission_state": "refused", "safe_to_discard": True,
        "last_failure_reason": "symbol_cap", "retry_unlock": UNLOCK,
    }
    cdir = tmp_path / "cachedb"
    (cdir / "orders").mkdir(parents=True, exist_ok=True)
    (cdir / "orders" / "order_retry_queue.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    rt = BotRuntimeStatesCollector().collect(str(cdir), now=now_s)
    assert "active_retry_queue" not in rt


def test_exempt_module_buys_outside_the_cap(capped_instrument):
    ctx = _ctx(5000.0, module="ai_executor")
    assert capped_instrument._apply_symbol_cap(ctx) is True and ctx.qty == 5000.0


def test_unknown_nav_fails_closed(capped_instrument, monkeypatch):
    monkeypatch.setattr(instrument_mod, "load_live_nav_point", lambda workspace_dir: None)
    with pytest.raises(ValueError):
        capped_instrument._apply_symbol_cap(_ctx(5000.0))
