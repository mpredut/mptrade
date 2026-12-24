#!/usr/bin/env python3
# check_cache_coherence.py -- checks the FRESHNESS and consistency of trend/price caches
# for ALL symbols (primary stream and non-primary entries from instruments.conf). Exits 1 if anything is stale.
# Run periodically (cron/loop) to detect a frozen cache.
import os
import sys
import time
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from account_cache_health import (  # noqa: E402
    DEFAULT_REQUIRED_VENUE_STREAMS,
    MAX_AGE_SEC as ACCOUNT_CACHE_MAX_AGE_SEC,
    SUPPORTED_HEALTH_VENUES,
    inspect_all_venues_health,
)
from botcore import (  # noqa: E402
    PRICE_FRESHNESS_MAX_AGE_SEC,
    SHORT_TREND_FRESHNESS_MAX_AGE_SEC,
    coerce_dict_maps,
    extract_current_price_item,
    extract_current_price_timestamp_sec,
    first_epoch_sec,
    first_pos_float,
    is_live_network_backfill_enabled,
    load_key_value_conf,
    summarize_current_price_cache_freshness,
)
from orchestratorOS.lib.technical_repair_ssot import (  # noqa: E402
    attempt_clock_sync_autorepair,
    gather_clock_sync_telemetry,
)
from cachepaths import (  # noqa: E402
    CACHE_ACCOUNT_HEALTH_FILENAME,
    CACHE_CURRENT_PRICE_FILENAME,
    CACHE_OHLC_24H_PREFIX,
    CACHE_SHORT_TREND_FILENAME,
    cache_ohlc_24h_filename,
    cache_symbol_variants,
    get_cachedb_dir,
    has_equity_suffix,
    is_equity_venue,
    resolve_cachedb_filepath,
    resolve_workspace_dir_from_cachedb,
)
from instrument_registry import (  # noqa: E402
    casefold_get,
    disabled_registry_symbols,
    is_symbol_market_open,
    monitored_order_symbols,
    symbols_for,
)
from providers.ai_circuit_breaker import parse_intent_circuit_breaker_config  # noqa: E402
from providers.nav_drawdown import append_nav_history_point, evaluate_nav_coherence_problems  # noqa: E402
from providers.nav_history_store import load_live_nav_point, load_nav_history_state  # noqa: E402
from providers.portfolio_state_store import resolve_venue_trade_cache_position  # noqa: E402
from state_io import read_json_dict, read_json_dict_cached  # noqa: E402
from verify_tools.account_cache_coherence import (  # noqa: E402
    evaluate_account_cache_coherence,
    load_account_cache_coherence_snapshot,
)

_DEFAULT_CACHEDB = os.path.join(ROOT, "cachedb")
CACHEDB = _DEFAULT_CACHEDB
SHORT_TREND_STALE_S = SHORT_TREND_FRESHNESS_MAX_AGE_SEC
CURRENT_PRICE_STALE_S = PRICE_FRESHNESS_MAX_AGE_SEC
STALE_S = SHORT_TREND_STALE_S
CURRENT_PRICE_STREAM_STALE_S = CURRENT_PRICE_STALE_S
OHLC_24H_STALE_S = 900.0
OHLC_24H_CLOSED_MAX_AGE_S = 4.0 * 86400.0
OHLC_24H_ORPHAN_STALE_S = 3600.0


def _effective_cachedb_dir() -> str:
    if os.path.abspath(CACHEDB) == os.path.abspath(_DEFAULT_CACHEDB):
        return get_cachedb_dir()
    return CACHEDB


def _resolve_account_health_path() -> Optional[str]:
    base_dir = _effective_cachedb_dir()
    for cand in (
        os.path.join(base_dir, "account", CACHE_ACCOUNT_HEALTH_FILENAME),
        os.path.join(base_dir, CACHE_ACCOUNT_HEALTH_FILENAME),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _required_venue_streams(venue: str, now_s: float) -> tuple[str, ...]:
    """Require balances alongside fills/open-orders when a venue's market is open."""
    if not is_equity_venue(venue):
        return ("filled_orders", "open_orders", "balances")
    v_syms = list(symbols_for(venue))
    if not v_syms or any(is_symbol_market_open(s, now_s) for s in v_syms):
        return ("filled_orders", "open_orders", "balances")
    return DEFAULT_REQUIRED_VENUE_STREAMS


def _fmt_age(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val:.1f}s"


def expected_symbols():
    """Use the registry without credentials; invalid configuration must fail the check."""
    syms = list(dict.fromkeys(symbols_for("binance") + monitored_order_symbols()))
    if not syms:
        raise ValueError("No configured symbols to verify")
    return syms


def check_clock_sync_coherence(
    *,
    auto_repair: bool = True,
    include_venue_probes: bool = True,
    gather_fn=None,
    repair_fn=None,
) -> tuple[dict, list[str]]:
    """Audit OS NTP + venue UTC clock alignment and trigger non-disruptive auto-repair on drift."""
    collect = gather_fn if callable(gather_fn) else gather_clock_sync_telemetry
    repair = repair_fn if callable(repair_fn) else attempt_clock_sync_autorepair
    tel = collect(include_venue_probes=include_venue_probes)
    repaired_msg = ""
    if auto_repair and isinstance(tel, dict) and tel.get("needs_repair"):
        ok_rep, repaired_msg = repair()
        print(f"   AUTO-REPAIR ({'OK' if ok_rep else 'FAIL'}): {repaired_msg}")
        tel = collect(include_venue_probes=include_venue_probes)
    os_clk = tel.get("os_clock") if isinstance(tel, dict) and isinstance(tel.get("os_clock"), dict) else {}
    v_probes = tel.get("venue_probes") if isinstance(tel, dict) and isinstance(tel.get("venue_probes"), dict) else {}
    v_parts = [
        f"{vk}={vp['offset_ms']:+.0f}ms(rtt={vp['rtt_ms']}ms)"
        if isinstance(vp, dict) and vp.get("ok")
        else f"{vk}=ERR({vp.get('error', 'fail') if isinstance(vp, dict) else 'fail'})"
        for vk, vp in sorted(v_probes.items())
    ]
    v_str = f" | venues: {', '.join(v_parts)}" if v_parts else ""
    healthy = bool(isinstance(tel, dict) and tel.get("healthy"))
    reasons = list(tel.get("reasons") or []) if isinstance(tel, dict) else ["clock_telemetry_invalid"]
    print(
        f"-- clock sync (OS NTP + venues): svc={os_clk.get('service', 'unknown')} "
        f"synced={os_clk.get('synchronized', False)} offset={os_clk.get('offset_ms', 'n/a')}ms "
        f"stratum={os_clk.get('stratum', 0)}{v_str} -> {'OK' if healthy else f'FAIL ({reasons})'}"
    )
    clock_problems = [] if healthy else [f"clock_sync {'; '.join(reasons)}"]
    return tel if isinstance(tel, dict) else {}, clock_problems


def _scan_ohlc_24h_disk_files(cache_dir: str) -> dict[str, str]:
    """Return ``{symbol_from_filename: full_path}`` for all ``cache_ohlc_24h_*.json`` files in ``cache_dir``."""
    found: dict[str, str] = {}
    for sub in ("prices", ""):
        scan_dir = os.path.join(cache_dir, sub) if sub else cache_dir
        if not os.path.isdir(scan_dir):
            continue
        try:
            names = sorted(os.listdir(scan_dir))
        except OSError:
            continue
        for fname in names:
            if not (fname.startswith(CACHE_OHLC_24H_PREFIX) and fname.endswith(".json")):
                continue
            sym = fname[len(CACHE_OHLC_24H_PREFIX) : -len(".json")].strip()
            if sym and sym not in found:
                found[sym] = os.path.join(scan_dir, fname)
    return found


def check_ohlc_24h_coherence(
    cache_dir: str,
    expected_syms: list[str],
    *,
    now_s: float,
    disabled_syms: Optional[frozenset[str]] = None,
    require_expected: bool = False,
    max_age_sec: float = OHLC_24H_STALE_S,
) -> list[str]:
    """Check freshness of active ``cache_ohlc_24h_<SYM>.json`` bars and detect stale disabled-symbol orphan files."""
    disk_files = _scan_ohlc_24h_disk_files(cache_dir)
    if not require_expected and not disk_files:
        return []

    if disabled_syms is None:
        ws_dir = resolve_workspace_dir_from_cachedb(cache_dir)
        disabled_set = {s.upper() for s in (disabled_registry_symbols(ws_dir) if ws_dir else disabled_registry_symbols())}
    else:
        disabled_set = {str(s).strip().upper() for s in disabled_syms if str(s).strip()}

    problems: list[str] = []
    checked_upper: set[str] = set()
    active_list = list(dict.fromkeys(expected_syms))
    active_upper = {s.upper() for s in active_list}
    for sym_disk in sorted(disk_files):
        if sym_disk.upper() not in active_upper and sym_disk.upper() not in disabled_set:
            active_list.append(sym_disk)
            active_upper.add(sym_disk.upper())

    print(f"-- {CACHE_OHLC_24H_PREFIX}*.json (open<{max_age_sec:.0f}s, closed<{OHLC_24H_CLOSED_MAX_AGE_S / 3600:.0f}h):")
    for sym in active_list:
        checked_upper.add(sym.upper())
        fpath = casefold_get(disk_files, sym)
        if fpath is None:
            cand_path = str(resolve_cachedb_filepath(os.path.join(cache_dir, cache_ohlc_24h_filename(sym))))
            if os.path.isfile(cand_path):
                fpath = cand_path
        if fpath is None:
            if require_expected:
                problems.append(f"ohlc_24h MISSING {sym}")
                print(f"   {sym:12} IS MISSING")
            continue
        doc = read_json_dict(fpath, default=None, recover_previous=True, repair_files=False)
        pts = doc.get("points") if isinstance(doc, dict) else None
        if not isinstance(pts, list) or not pts:
            problems.append(f"ohlc_24h EMPTY {sym}")
            print(f"   {sym:12} points=0 -> INVALID/EMPTY")
            continue
        last_pt = pts[-1]
        last_bar_ts = first_epoch_sec(
            last_pt[0] if isinstance(last_pt, (list, tuple)) and last_pt else None,
            default=0.0,
            allow_iso=True,
        ) or 0.0
        doc_ts = first_epoch_sec(doc.get("ts") if isinstance(doc, dict) else None, default=0.0, allow_iso=True) or 0.0
        bar_age = (now_s - last_bar_ts) if last_bar_ts > 0.0 else 1e9
        doc_age = (now_s - doc_ts) if doc_ts > 0.0 else bar_age
        market_open = is_symbol_market_open(sym, now_s)
        is_eq = has_equity_suffix(sym)
        if not market_open:
            lim_s = OHLC_24H_CLOSED_MAX_AGE_S
            ok = last_bar_ts > 0.0 and -60.0 <= bar_age < lim_s
            eff_age = bar_age
        elif is_eq:
            # Illiquid RTH equities (e.g. RGNT) can have multi-hour intraday gaps AND weekend/3-day-holiday gaps
            # (up to 89.5h; plus normalize_yahoo_5d_chart_bars trims <15m after a >2h gap), so enforce 15m refresh SLA
            # on doc_age while bounding bar_age by OHLC_24H_CLOSED_MAX_AGE_S (96h).
            if bar_age >= OHLC_24H_CLOSED_MAX_AGE_S or bar_age < -60.0:
                lim_s = OHLC_24H_CLOSED_MAX_AGE_S
                ok = False
                eff_age = bar_age
            else:
                lim_s = max_age_sec
                ok = last_bar_ts > 0.0 and -60.0 <= doc_age < lim_s
                eff_age = doc_age
        else:
            lim_s = max_age_sec
            ok = last_bar_ts > 0.0 and -60.0 <= bar_age < lim_s
            eff_age = bar_age
        if not ok:
            problems.append(f"ohlc_24h {sym} age={eff_age:.1f}s>={lim_s:.0f}s")
        print(
            f"   {sym:12} bars={len(pts):3d} last_bar_age={_fmt_age(bar_age if last_bar_ts > 0.0 else None):>8} "
            f"({'open' if market_open else 'closed'}) -> {'OK' if ok else 'STALE/INVALID'}"
        )

    # Detect stale orphan files belonging to disabled registry symbols (prevents dead caches poisoning consumers).
    for sym_disk, fpath in sorted(disk_files.items()):
        if sym_disk.upper() in checked_upper:
            continue
        doc = read_json_dict(fpath, default=None, recover_previous=False, repair_files=False)
        pts = doc.get("points") if isinstance(doc, dict) else None
        last_bar_ts = (
            first_epoch_sec(
                pts[-1][0] if isinstance(pts, list) and pts and isinstance(pts[-1], (list, tuple)) and pts[-1] else None,
                doc.get("ts") if isinstance(doc, dict) else None,
                default=0.0,
                allow_iso=True,
            )
            or 0.0
        )
        if last_bar_ts <= 0.0:
            try:
                last_bar_ts = os.path.getmtime(fpath)
            except OSError:
                last_bar_ts = 0.0
        age = (now_s - last_bar_ts) if last_bar_ts > 0.0 else 1e9
        if age >= OHLC_24H_ORPHAN_STALE_S:
            age_h = age / 3600.0
            problems.append(f"ohlc_24h_orphan {sym_disk} age={age_h:.1f}h (disabled)")
            print(f"   {sym_disk:12} ORPHAN/DISABLED age={age_h:.1f}h -> STALE_ORPHAN")
    return problems


def check_nav_coherence(workspace_dir: str, *, now_s: float) -> list[str]:
    """Audit the Unified NAV (read-only) with ``evaluate_nav_coherence_problems``: the holdings missing from it for
    want of a price feed, and its unexplained steps.

    The holdings without a price are printed every run, with their cost where it is known: the cached fills give it
    exactly, the running amount of the NAV points covers the holdings whose fills are not cached.
    """
    points = load_nav_history_state(workspace_dir)
    if (live_pt := load_live_nav_point(workspace_dir, now_ts=now_s)) is not None:
        points, _ = append_nav_history_point(points, live_pt, min_interval_sec=0.0)
    newest = points[-1] if points else {}
    unpriced = newest.get("unpriced_qty") or {}
    costs = newest.setdefault("unpriced_cost_usd", {})
    for key, qty in unpriced.items():
        venue, symbol = key.split(":", 1)
        position = resolve_venue_trade_cache_position(
            venue,
            symbol,
            os.path.join(workspace_dir, "cachedb"),
            held_qty=qty,
            read_json_fn=read_json_dict_cached,
            now_ts=now_s,
        )
        if position is not None and position["cost"] > 0.0:
            costs[key] = position["cost"]
    guard_conf = load_key_value_conf(workspace_dir, filenames=("order_guard.conf",))
    limit_pct = parse_intent_circuit_breaker_config(guard_conf)["daily_nav_dd_limit_pct"]
    problems = evaluate_nav_coherence_problems(points, now_ts=now_s, limit_pct=limit_pct)
    print(f"-- NAV coherence (daily drawdown limit {limit_pct:.1f}%; points={len(points)}):")
    if unpriced:
        print(
            f"   unpriced holdings ({len(unpriced)}): "
            + ", ".join(f"{k}={q:g}" + (f"({costs[k]:.2f}USD)" if k in costs else "") for k, q in unpriced.items())
        )
    for prob in problems:
        print(f"   FAIL {prob}")
    if not problems:
        print("   nothing material missing from NAV, recent NAV steps explained -> OK")
    return problems


def main() -> int:
    now = time.time()
    problems = []
    print(
        f"=== cache coherence @ {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"(price<{CURRENT_PRICE_STALE_S:.1f}s, trend<{SHORT_TREND_STALE_S:.1f}s) ==="
    )
    exp = expected_symbols()
    print(f"expected symbols: {exp}")

    def _record_symbol_status(cache_label: str, sym: str, status: str) -> None:
        problems.append(f"{cache_label} {status} {sym}")
        print(f"   {sym:10} IS {status}")

    # 1. short trend
    raw_st = read_json_dict(os.path.join(CACHEDB, CACHE_SHORT_TREND_FILENAME), default=None, recover_previous=True) or {}
    (st_d,) = coerce_dict_maps(raw_st)
    it, st_fetchtime = coerce_dict_maps(st_d.get("items", st_d), st_d.get("fetchtime"))
    print(f"-- {CACHE_SHORT_TREND_FILENAME}: {sorted(k for k in it.keys() if k != 'fetchtime')}")
    for s in exp:
        e = None
        matched_st = s
        for cand in cache_symbol_variants(s, include_original=True, include_base=True):
            cand_entry = casefold_get(it, cand)
            if isinstance(cand_entry, dict) and cand_entry:
                e = cand_entry
                matched_st = cand
                break
        if not isinstance(e, dict) or not e:
            _record_symbol_status("short_trend", s, status="MISSING")
            continue
        ts_val = (
            first_epoch_sec(
                e.get("ts"),
                e.get("timestamp"),
                e.get("time"),
                casefold_get(st_fetchtime, matched_st),
                casefold_get(st_fetchtime, s),
                default=0.0,
                allow_iso=True,
            )
            or 0.0
        )
        age = now - ts_val if ts_val > 0 else 1e9
        px = first_pos_float(e.get("current_price"), e.get("price"), default=None)
        px_ok = px is not None
        market_open = is_symbol_market_open(s, now)
        ok = px_ok and age >= -60.0 and (not market_open or (-5.0 <= age < SHORT_TREND_STALE_S))
        if not ok:
            problems.append(f"short_trend {s} age={age:.1f}s px={px}")
        print(
            f"   {s:10} age={age:6.1f}s growth_coefficient={e.get('growth_coefficient')} "
            f"gradient_recent={e.get('gradient_recent')} price={px} -> {'OK' if ok else 'STALE/INVALID'}"
        )

    # 2. current price
    cp = read_json_dict(os.path.join(CACHEDB, CACHE_CURRENT_PRICE_FILENAME), default=None, recover_previous=True) or {}
    # format: {'fetchtime': {...}, 'items': {symbol: price_or_rows}} (or directly per symbol)
    (cp_d,) = coerce_dict_maps(cp)
    items, fetchtime_map = coerce_dict_maps(cp_d.get("items", cp_d), cp_d.get("fetchtime"))
    print(f"-- {CACHE_CURRENT_PRICE_FILENAME}: {sorted(k for k in items.keys() if k != 'fetchtime')}")
    cp_open_ages = []
    for s in exp:
        entries = None
        matched_key = s
        for cand in cache_symbol_variants(s, include_original=True, include_base=True):
            cand_val = casefold_get(items, cand)
            if cand_val is not None:
                entries = cand_val
                matched_key = cand
                break
        if entries is None or (isinstance(entries, (list, dict, str)) and not entries):
            _record_symbol_status("currentprice", s, "MISSING")
            continue

        px_val = extract_current_price_item(entries) or 0.0
        ft_matched = casefold_get(fetchtime_map, matched_key)
        ft_sym = casefold_get(fetchtime_map, s)
        ts_sec_val, valid_struct = extract_current_price_timestamp_sec(entries, ft_matched, ft_sym)

        if not valid_struct or px_val <= 0:
            _record_symbol_status("currentprice", sym=s, status="INVALID")
            continue

        age = (now - ts_sec_val) if ts_sec_val > 0 else 1e9
        market_open = is_symbol_market_open(s, now)
        sym_stale_s = (
            max(CURRENT_PRICE_STALE_S, SHORT_TREND_STALE_S)
            if has_equity_suffix(s)
            else CURRENT_PRICE_STALE_S
        )
        if market_open:
            cp_open_ages.append((age, sym_stale_s))
        ok = px_val > 0 and age >= -60.0 and (not market_open or (-5.0 <= age < sym_stale_s))
        if not ok:
            problems.append(f"currentprice {s} age={age:.2f}s>={sym_stale_s:.1f}s")
        print(f"   {s:10} age={age:6.2f}s price={px_val} -> {'OK' if ok else 'STALE'}")

    stream_summary = summarize_current_price_cache_freshness(
        cp,
        now_ts=now,
        max_age_sec=CURRENT_PRICE_STREAM_STALE_S,
        market_open_fn=lambda sym: is_symbol_market_open(sym, now),
    )
    if cp_open_ages and not stream_summary["ws_realtime_fresh"]:
        freshest = min(a for a, _ in cp_open_ages)
        stream_ceil = min(lim for _, lim in cp_open_ages)
        if freshest >= stream_ceil:
            problems.append(
                f"currentprice_stream freshest_age={freshest:.2f}s>={stream_ceil:.1f}s"
            )
            print(
                f"   STREAM     freshest_age={freshest:.2f}s -> STALE "
                f"(>={stream_ceil:.1f}s SSOT freshness threshold)"
            )

    # 2b. 24h 5m OHLCV rolling caches (active freshness + stale disabled-symbol orphan detection)
    eff_cache_dir = _effective_cachedb_dir()
    is_default_cache = os.path.abspath(eff_cache_dir) == os.path.abspath(_DEFAULT_CACHEDB)
    problems.extend(
        check_ohlc_24h_coherence(
            eff_cache_dir,
            exp,
            now_s=now,
            require_expected=is_default_cache,
        )
    )

    # 3. multi-venue account cache health
    health_path = _resolve_account_health_path()
    if health_path is not None:
        req_by_venue = {v: _required_venue_streams(v, now) for v in SUPPORTED_HEALTH_VENUES}
        venue_health = inspect_all_venues_health(
            path=health_path,
            now_ms=round(now * 1000),
            required_streams_by_venue=req_by_venue,
        )
        print(f"-- {CACHE_ACCOUNT_HEALTH_FILENAME} (max_age<{ACCOUNT_CACHE_MAX_AGE_SEC:.0f}s):")
        for v_key, st in venue_health.items():
            if not st.ready:
                problems.append(f"account_health {v_key} {st.reason}")
            print(
                f"   {v_key:12} filled={_fmt_age(st.filled_orders_age_sec):>7} "
                f"open={_fmt_age(st.open_orders_age_sec):>7} "
                f"bal={_fmt_age(st.balances_age_sec):>7} "
                f"trades={_fmt_age(st.trades_age_sec):>7} "
                f"-> {'OK' if st.ready else f'FAIL ({st.reason})'}"
            )
    elif os.path.abspath(_effective_cachedb_dir()) == os.path.abspath(_DEFAULT_CACHEDB):
        problems.append("account_health MISSING")
        print(f"-- {CACHE_ACCOUNT_HEALTH_FILENAME}: MISSING")

    # 4. cross-cache event reflection coherence (open/filled/trade/balance/ledger/health)
    coh_snap = load_account_cache_coherence_snapshot(
        eff_cache_dir,
        now_s=now,
        venues=SUPPORTED_HEALTH_VENUES,
        health_path=health_path,
        include_ledger=True,
    )
    has_any_acct_files = any(
        ev.open_file_exists or ev.filled_file_exists or ev.balance_file_exists
        for ev in coh_snap.venues.values()
    )
    if is_default_cache or has_any_acct_files or coh_snap.ledger_present:
        coh_violations = evaluate_account_cache_coherence(
            coh_snap,
            require_health_disk_files=bool(is_default_cache or has_any_acct_files),
        )
        print(f"-- cross-cache event coherence ({len(coh_snap.venues)} venues, ledger={'yes' if coh_snap.ledger_present else 'no'}):")
        if coh_violations:
            for viol in coh_violations:
                problems.append(f"cross_cache {viol.venue} {viol.rule}")
                print(f"   FAIL {viol.format_line()}")
        else:
            print("   all venue reflections (open/filled/trade/balance/ledger/health) -> OK")

    # 5. OS & venue clock sync (live runs probe Binance/Kraken UTC and auto-repair via trading-admin)
    if is_default_cache and is_live_network_backfill_enabled():
        _, clock_problems = check_clock_sync_coherence(auto_repair=True, include_venue_probes=True)
        problems.extend(clock_problems)

    # 6. Unified NAV coherence (no material holding without a price; material steps explained)
    if is_default_cache:
        problems.extend(check_nav_coherence(ROOT, now_s=now))

    if problems:
        print(f"\nERROR: cache_coherence PROBLEMS ({len(problems)}): {problems}")
    else:
        print("\nOK — every cache is FRESH and coherent for all symbols")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
