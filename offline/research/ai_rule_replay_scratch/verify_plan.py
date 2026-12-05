"""Read-only verification of the agreed plan against the AI's real orders (Binance crypto, 1 Nov - 4 Dec 2026).
Nothing is written to the repository or to any venue."""
import sys, json, glob, bisect, collections, datetime as dt
sys.path.insert(0, '/home/predut/mptrade')
import order_guard as og
from botcore import profit_diff_pct
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
ROOT = '/home/predut/mptrade/'
SYMS = ('BTCUSDC', 'TAOUSDC', 'ARBUSDC')
# ---- prices (1m) ----
K = {}
for s in SYMS:
    rows = json.load(open(SP + f'kl33/{s}_1m.json'))
    K[s] = ([r[0] for r in rows], [r[1] for r in rows])
def px_at(sym, t_ms):
    ts, cs = K[sym]; i = bisect.bisect_right(ts, t_ms) - 1
    return cs[i] if 0 <= i < len(cs) and t_ms - ts[i] < 180000 else None
def slope_sign(sym, t_ms):
    """GT_S stand-in: recency-weighted slope over the last 4 closed minutes before t."""
    ts, cs = K[sym]; i = bisect.bisect_right(ts, t_ms - 60000) - 1
    if i < 4: return None
    p = 3.0 if sym == 'BTCUSDC' else 2.0
    return sum(((k + 1) ** p) * (cs[i - 3 + k] - cs[i - 4 + k]) for k in range(4))
def fwd(sym, t_ms, px, h):
    ts, cs = K[sym]; tgt = t_ms + h * 3600000
    if tgt > ts[-1]: return (cs[-1] / px - 1) * 100, False
    return (px_at(sym, tgt) / px - 1) * 100, True
# ---- fills (all actors) ----
orders = collections.defaultdict(dict)
for line in open(ROOT + 'cachedb/account/cache_trade_binance.jsonl'):
    try: t = json.loads(line)['i']
    except Exception: continue
    if t.get('symbol') not in SYMS: continue
    side = 'BUY' if t.get('isBuyer') else 'SELL'
    o = orders[(t['symbol'], side)].setdefault(str(t['orderId']), {'orderId': str(t['orderId']), 'q': 0.0, 'usd': 0.0, 'time': 0, 't0': 1e18, 'cid': str(t.get('clientOrderId') or '')})
    q = float(t['qty']); o['q'] += q; o['usd'] += q * float(t['price']); o['time'] = max(o['time'], int(t['time'])); o['t0'] = min(o['t0'], int(t['time']))
flat = {k: sorted(({'orderId': o['orderId'], 'price': o['usd'] / o['q'], 'executedQty': o['q'], 'usd': o['usd'], 'time': o['time'], 't0': o['t0'], 'cid': o['cid'], 'status': 'FILLED'} for o in v.values() if o['q'] > 0), key=lambda z: z['time']) for k, v in orders.items()}
class HistProvider:
    name = 'binance'
    def __init__(self, t_ms): self.t = t_ms
    def get_orders(self, symbol, side, window_s):
        lo = self.t - window_s * 1000.0
        return [o for o in flat.get((symbol, side), []) if lo <= o['time'] < self.t]
def gprof(symbol, side, px, t_ms, window_h, mode):
    p = HistProvider(t_ms); opp = 'SELL' if side == 'BUY' else 'BUY'
    recent = p.get_orders(symbol, opp, window_h * 3600.0)
    ref = og._resolve_window_ref_from_orders(p, symbol, side, window_h * 3600.0, recent, eff_mode=mode) if recent else None
    if ref is None: return True
    return profit_diff_pct(side, px, ref) >= 1.15
def buys_window(sym, t_ms, hours):
    lo = t_ms - hours * 3600000
    return [o for o in flat.get((sym, 'BUY'), []) if lo <= o['time'] < t_ms]
def vwap(os_):
    q = sum(o['executedQty'] for o in os_); return (sum(o['usd'] for o in os_) / q) if q > 0 else None
# ---- NAV ----
nav_pts = json.load(open(ROOT + 'statedb/portfolio/nav_history_state.json'))['points']
nav_ts = [p['ts'] for p in nav_pts]
def nav_at(t_s):
    i = bisect.bisect_right(nav_ts, t_s) - 1
    return nav_pts[i]['nav_usd'] if i >= 0 else nav_pts[0]['nav_usd']
# ---- AI intents ----
d = json.load(open(ROOT + 'statedb/orders/auto_order_intents_state.json'))
items = d.get('intents') if isinstance(d, dict) else d
if isinstance(items, dict): items = list(items.values())
by_oid = {}
for sd in ('BUY', 'SELL'):
    for s in SYMS:
        for o in flat.get((s, sd), []): by_oid[o['orderId']] = o
T_START = dt.datetime(2026, 11, 2).timestamp()
rows = []
for it in items:
    if it.get('venue') != 'binance' or it.get('symbol') not in SYMS or it.get('decision') not in ('BUY', 'SELL') or it.get('timestamp', 0) < T_START:
        continue
    ep = it.get('execution_payload') if isinstance(it.get('execution_payload'), dict) else {}
    o = by_oid.get(str(ep.get('orderId'))) if ep.get('orderId') is not None else None
    sym = it['symbol']; side = it['decision']; t_ms = int(it['timestamp'] * 1000)
    px = it.get('limit_price') or it.get('requested_price') or it.get('reference_price')
    ref = it.get('reference_price') or px_at(sym, t_ms) or px
    if not px or not ref: continue
    r = dict(iid=it['intent_id'], t=it['timestamp'], sym=sym, side=side, px=px, conf=float(it.get('confidence') or 0), status=it.get('status'),
             otype=str(it.get('order_type') or '').upper(), urg=it.get('urgency'), offset=((ref - px) / ref * 100.0 if side == 'BUY' else (px - ref) / ref * 100.0),
             cb=it.get('circuit_breaker_reason') or '', filled=o is not None)
    r['gp'] = gprof(sym, side, px, t_ms, 72 if side == 'BUY' else 336, 'strict' if side == 'BUY' else 'hybrid')
    r['slope'] = slope_sign(sym, t_ms)
    if side == 'BUY':
        b24 = buys_window(sym, t_ms, 24); b14 = buys_window(sym, t_ms, 336)
        a24, a14 = vwap(b24), vwap(b14)
        r['uw24'] = bool(a24 is not None and px < a24); r['uw14'] = bool(a14 is not None and px < a14); r['used24'] = sum(o_['usd'] for o_ in b24)
    if o is not None:
        r['usd'] = o['usd']; r['fpx'] = o['price']; r['ft'] = o['time']
        r['f24'], r['done24'] = fwd(sym, o['time'], o['price'], 24)
        r['f6'], _ = fwd(sym, o['time'], o['price'], 6)
    else:
        r['f24x'], r['done24x'] = fwd(sym, t_ms, px_at(sym, t_ms) or px, 24)
    rows.append(r)
json.dump(rows, open(SP + 'an/verify_rows.json', 'w'), default=float)
buys = [r for r in rows if r['side'] == 'BUY' and r['filled']]
def show(sel, label):
    u = sum(r['usd'] for r in sel)
    if not sel: print(f"  {label:58} none"); return
    eff = sum(r['usd'] * r['f24'] / 100 for r in sel)
    print(f"  {label:58} n={len(sel):3d} usd={u:8,.0f}  24h {eff / u * 100:+5.2f}%  right {sum(1 for r in sel if r['f24'] > 0) / len(sel) * 100:3.0f}%  effect {eff:+7.0f}$")
print(f"AI BUY orders with fills, Binance BTC/TAO/ARB, {dt.datetime.fromtimestamp(min(r['t'] for r in buys)):%d %b} - {dt.datetime.fromtimestamp(max(r['t'] for r in buys)):%d %b} (last day marked to the latest price)")
show(buys, 'all AI buys')
print(' C1 by profit gate (strict, 72h window) at placement:')
show([r for r in buys if r['gp']], 'pass (guarded lane)'); show([r for r in buys if not r['gp']], 'refused (override lane)')
print(' C2 by short-slope sign at placement (GT_S stand-in); near = limit within 1.15% of spot:')
for lab, cond in (('pass', lambda r: r['gp']), ('refused', lambda r: not r['gp'])):
    for nlab, ncond in (('near', lambda r: r['offset'] < 1.15), ('resting deeper', lambda r: r['offset'] >= 1.15)):
        for slab, scond in (('slope>0', lambda r: (r['slope'] or 0) > 0), ('slope<0', lambda r: (r['slope'] or 0) < 0)):
            show([r for r in buys if cond(r) and ncond(r) and scond(r)], f'profit {lab}, {nlab}, {slab}')
print(' C3 guarded-lane buys by the two "at a loss" definitions:')
g = [r for r in buys if r['gp']]
show([r for r in g if not r['uw24'] and not r['uw14']], 'not at a loss by either')
show([r for r in g if r['uw24'] and r['uw14']], 'at a loss by both')
show([r for r in g if not r['uw24'] and r['uw14']], 'at a loss only by the 14-day average (missed today)')
show([r for r in g if r['uw24'] and not r['uw14']], 'at a loss only by the 24h average')
print(' C3b all AI buys by the two definitions:')
show([r for r in buys if not r['uw24'] and r['uw14']], 'at a loss only by the 14-day average')
show([r for r in buys if r['uw24'] and not r['uw14']], 'at a loss only by the 24h average')
print(' C5 by declared confidence:')
show([r for r in buys if r['conf'] >= 0.92], 'conf >= 0.92'); show([r for r in buys if r['conf'] < 0.92], 'conf < 0.92')

# ---- C2b: is the slope effect real or just "which day"? excess vs the mean 24h forward return of all minutes of the same symbol-day ----
day_mean = {}
def day_base(sym, t_ms):
    key = (sym, t_ms // 86400000)
    if key not in day_mean:
        ts, cs = K[sym]; lo = bisect.bisect_left(ts, key[1] * 86400000); hi = bisect.bisect_left(ts, (key[1] + 1) * 86400000)
        vals = []
        for i in range(lo, hi, 5):
            j = i + 1440
            vals.append((cs[j] / cs[i] - 1) * 100 if j < len(cs) else (cs[-1] / cs[i] - 1) * 100)
        day_mean[key] = sum(vals) / len(vals) if vals else 0.0
    return day_mean[key]
print('\n C2b near-spot AI buys: result vs a random minute of the same symbol and day (excess), by slope sign at placement')
for lab, cond in (('profit pass', lambda r: r['gp']), ('profit refused', lambda r: not r['gp']), ('all', lambda r: True)):
    for slab, scond in (('slope>0', lambda r: (r['slope'] or 0) > 0), ('slope<0', lambda r: (r['slope'] or 0) < 0)):
        sel = [r for r in buys if cond(r) and r['offset'] < 1.15 and scond(r)]
        if not sel: continue
        u = sum(r['usd'] for r in sel); ex = sum(r['usd'] * (r['f24'] - day_base(r['sym'], r['ft'])) for r in sel) / u
        days = collections.Counter(dt.datetime.fromtimestamp(r['t']).strftime('%m-%d') for r in sel)
        late = sum(r['usd'] for r in sel if r['t'] >= dt.datetime(2026, 12, 2).timestamp())
        print(f"  {lab:15} {slab}: n={len(sel):3d} usd={u:7,.0f} raw {sum(r['usd']*r['f24'] for r in sel)/u:+5.2f}%  excess vs same day {ex:+5.2f}%  share of usd on 2-4 Dec {100*late/u:3.0f}%")
print(' C2c deep resting AI buys (>=1.15% below spot): excess vs same day')
for lab, cond in (('profit pass', lambda r: r['gp']), ('profit refused', lambda r: not r['gp'])):
    sel = [r for r in buys if cond(r) and r['offset'] >= 1.15]
    if sel:
        u = sum(r['usd'] for r in sel); ex = sum(r['usd'] * (r['f24'] - day_base(r['sym'], r['ft'])) for r in sel) / u
        print(f"  {lab:15}: n={len(sel):3d} usd={u:7,.0f} raw {sum(r['usd']*r['f24'] for r in sel)/u:+5.2f}%  excess vs same day {ex:+5.2f}%")

# ---- C4: sequential policy simulation on the real order flow (bots and operator unchanged; AI BUY notional scaled by the policy) ----
feat = {str((it.get('execution_payload') or {}).get('orderId')): None for it in items if isinstance(it.get('execution_payload'), dict)}
rid = {}
for it in items:
    ep = it.get('execution_payload') if isinstance(it.get('execution_payload'), dict) else {}
    if ep.get('orderId') is not None: rid[str(ep['orderId'])] = it['intent_id']
rmap = {r['iid']: r for r in rows}
def simulate(policy, w=0.15, cash=2500.0, budget_pct=30.0):
    tot_usd = 0.0; tot_eff = 0.0; blocked_usd = 0.0
    for sym in SYMS:
        hist = []   # (time, allowed usd) for every buyer
        for o in flat.get((sym, 'BUY'), []):
            r = rmap.get(rid.get(o['orderId'], ''))
            if r is None or r.get('side') != 'BUY' or not r.get('filled') or o['time'] < T_START * 1000:
                hist.append((o['time'], o['usd'])); continue
            t_ms = int(r['t'] * 1000)
            used = sum(u for (tt, u) in hist if t_ms - 86400000 <= tt < t_ms)
            left_budget = max(0.0, budget_pct / 100.0 * nav_at(r['t']) - used)
            left_q = max(0.0, w * (used + cash) - used)
            near = r['offset'] < 1.15; down = (r['slope'] or 0) < 0
            allowed = policy(r, o['usd'], left_budget, left_q, near, down)
            if allowed < 10.0: allowed = 0.0
            hist.append((o['time'], allowed))
            tot_usd += allowed; tot_eff += allowed * r['f24'] / 100.0; blocked_usd += o['usd'] - allowed
    return tot_usd, tot_eff
def P0(r, usd, lb, lq, near, down): return usd
def P1a(r, usd, lb, lq, near, down):      # live since 15:50, AI declares 0.92 whenever a gate refuses
    return min(usd, lb) if (not r['gp'] or (near and down) or r['uw24']) else usd
def P1b(r, usd, lb, lq, near, down):      # live since 15:50, AI never declares 0.92
    if not r['gp'] or (near and down): return 0.0
    return min(usd, lb) if r['uw24'] else usd
def P2(r, usd, lb, lq, near, down):       # + bots' weight limit on the override lane (GT_S still overridable)
    if not r['gp'] or (near and down): return min(usd, lb, lq)
    return min(usd, lb) if r['uw24'] else usd
def P3(r, usd, lb, lq, near, down):       # + GT_S not overridable (near-spot buys only)
    if near and down: return 0.0
    if not r['gp']: return min(usd, lb, lq)
    return min(usd, lb) if r['uw24'] else usd
def P3u(r, usd, lb, lq, near, down):      # P3 with "at a loss" by the 14-day average
    if near and down: return 0.0
    if not r['gp']: return min(usd, lb, lq)
    return min(usd, lb) if r['uw14'] else usd
def P4(r, usd, lb, lq, near, down):       # GT_S not overridable, but NO weight limit on override (budget only)
    if near and down: return 0.0
    return min(usd, lb) if (not r['gp'] or r['uw24']) else usd
print('\n C4 sequential simulation on the real AI BUY flow (AI notional kept, result after 24h):')
for lab, pol, kw in (
    ('P0 actual history (all guards bypassed)', P0, {}),
    ('P1a live rules, AI always declares 0.92', P1a, {}),
    ('P1b live rules, AI never declares 0.92', P1b, {}),
    ('P2  + weight limit on override, cash 2.5k', P2, dict(cash=2500.0)),
    ('P2  + weight limit on override, cash 8k', P2, dict(cash=8000.0)),
    ('P4  live + GT_S not overridable (no weight limit)', P4, {}),
    ('P3  weight limit + GT_S not overridable, cash 2.5k', P3, dict(cash=2500.0)),
    ('P3  weight limit + GT_S not overridable, cash 8k', P3, dict(cash=8000.0)),
    ('P3u same as P3 (2.5k) with 14-day "at a loss"', P3u, dict(cash=2500.0)),
):
    u, e = simulate(pol, **kw)
    print(f"  {lab:52} AI buys {u:8,.0f}$  result {e:+7.0f}$")

# ---- SELL side: lanes, confidence, GT_S ----
sells = [r for r in rows if r['side'] == 'SELL' and r['filled']]
def show_s(sel, label):
    u = sum(r['usd'] for r in sel)
    if not sel: print(f"  {label:58} none"); return
    eff = -sum(r['usd'] * r['f24'] / 100 for r in sel)      # a SELL gains when the price falls afterwards
    print(f"  {label:58} n={len(sel):3d} usd={u:8,.0f}  price 24h later {-eff / u * 100:+5.2f}%  right {sum(1 for r in sel if r['f24'] < 0) / len(sel) * 100:3.0f}%  effect {eff:+7.0f}$")
print(f"\nAI SELL orders with fills, same scope")
show_s(sells, 'all AI sells')
print(' S1 by profit gate (hybrid, 14 days):')
show_s([r for r in sells if r['gp']], 'in profit (guarded lane)'); show_s([r for r in sells if not r['gp']], 'below profit = stop-loss lane')
print(' S2 stop-loss lane by declared confidence (the live rule needs >= 0.92):')
show_s([r for r in sells if not r['gp'] and r['conf'] >= 0.92], 'stop-loss, conf >= 0.92'); show_s([r for r in sells if not r['gp'] and r['conf'] < 0.92], 'stop-loss, conf < 0.92 (blocked by the live rule)')
print(' S3 by short-slope sign at placement (GT_S on SELL would wait while slope>0), near-market sells only:')
for lab, cond in (('in profit', lambda r: r['gp']), ('stop-loss', lambda r: not r['gp'])):
    for slab, scond in (('slope>0 (GT_S would wait)', lambda r: (r['slope'] or 0) > 0), ('slope<0 (GT_S lets through)', lambda r: (r['slope'] or 0) < 0)):
        show_s([r for r in sells if cond(r) and abs(r['offset']) < 1.15 and scond(r)], f'{lab}, {slab}')

# ---- D: what the AI-only guards actually blocked, and what the price did next ----
print("\nAI-only guard blocks on record (Binance BTC/TAO/ARB), with the price move after the block")
blk = [r for r in rows if r['cb']]
grp = collections.defaultdict(list)
for r in blk:
    grp[r['cb'].split('(')[0]].append(r)
for name, sel in sorted(grp.items()):
    print(f"  {name}: {len(sel)} blocks")
    for r in sorted(sel, key=lambda z: z['t']):
        f6, _ = fwd(r['sym'], int(r['t'] * 1000), px_at(r['sym'], int(r['t'] * 1000)) or r['px'], 6)
        f24 = r.get('f24x')
        good = (f24 < 0) if r['side'] == 'BUY' else (f24 > 0)
        print(f"     {dt.datetime.fromtimestamp(r['t']):%d %b %H:%M} {r['sym']:8} {r['side']:4} conf {r['conf']:.2f} gp={'pass' if r['gp'] else 'refused'} | 6h {f6:+5.2f}%  24h {f24:+5.2f}% -> block {'right' if good else 'wrong'} | {r['cb'][:95]}")
other = collections.Counter(r['status'] for r in rows if r['status'] != 'EXECUTED')
print('  other non-executed statuses in scope:', dict(other))

# ---- V4: the prompt's guard flag (price vs the LAST opposite fill) against the real gate the lane uses ----
def last_opp_px(sym, side, t_ms):
    opp = 'SELL' if side == 'BUY' else 'BUY'
    prev = [o for o in flat.get((sym, opp), []) if o['time'] < t_ms and o['time'] >= t_ms - 336 * 3600000]
    return prev[-1]['price'] if prev else None
print("\nPrompt flag (last opposite fill) vs real gate, on every AI BUY/SELL intent in scope")
for side in ('BUY', 'SELL'):
    c = collections.Counter()
    for r in rows:
        if r['side'] != side: continue
        ref = last_opp_px(r['sym'], side, int(r['t'] * 1000))
        probe_ok = True if ref is None else profit_diff_pct(side, r['px'], ref) >= 1.15
        c[(probe_ok, r['gp'])] += 1
    n = sum(c.values())
    print(f"  {side}: n={n} | both pass {c[(True, True)]} | both refuse {c[(False, False)]} | prompt says OK but gate refuses {c[(True, False)]} ({100*c[(True, False)]/n:.0f}%) | prompt flags but gate passes {c[(False, True)]} ({100*c[(False, True)]/n:.0f}%)")
