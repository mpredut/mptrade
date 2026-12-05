"""Score the deterministic gates on bot orders over ~33 days: what did the price do after each BLOCK?
BUY block is 'right' if the price was lower 24h later; SELL block is 'right' if it was higher."""
import json, glob, bisect, collections, datetime as dt
KL = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/kl/'
K = {s: json.load(open(KL + f'{s}_1h.json')) for s in ('BTCUSDC', 'TAOUSDC', 'ARBUSDC', 'HYPEUSDC')}
KT = {s: [r[0] for r in v] for s, v in K.items()}
def close_after(sym, t_ms, h):
    tgt = t_ms + h * 3600000
    if tgt > KT[sym][-1] + 3600000: return None
    i = bisect.bisect_right(KT[sym], tgt - 3600000) - 1
    return K[sym][i][3] if 0 <= i < len(K[sym]) else None
ev = []
for f in sorted(glob.glob('/home/predut/mptrade/statedb/orders/order_events_2026-1[12]-*.jsonl')):
    for l in open(f):
        try: e = json.loads(l)
        except Exception: continue
        if e.get('ev') in ('GUARD_BLOCKED', 'SUBMIT_REFUSED') and e.get('sym') in K and e.get('side') in ('BUY', 'SELL') and e.get('px'):
            ev.append(e)
print('blocked bot-order events with price:', len(ev), 'from', dt.datetime.fromtimestamp(ev[0]['ts']).strftime('%d %b'), 'to', dt.datetime.fromtimestamp(ev[-1]['ts']).strftime('%d %b'))
print('raw counts by reason:', collections.Counter(str(e.get('reason')) for e in ev).most_common(8))
# dedupe retries: one observation per (owner, symbol, side, reason, hour)
seen = {}
for e in ev:
    k = (e.get('owner'), e['sym'], e['side'], str(e.get('reason')), int(e['ts'] // 3600))
    seen.setdefault(k, e)
obs = list(seen.values())
def score(sel, h):
    out = []
    for e in sel:
        c = close_after(e['sym'], int(e['ts'] * 1000), h)
        if c: out.append((c / float(e['px']) - 1) * 100)
    return out
print(f"\n{'gate (reason)':24} side  obs | after 24h: mean move, block right | after 72h: mean move, block right")
for reason in ('profit_guard', 'trend_deferred', 'intelligence_guard', 'qty_zero_after_policy'):
    for side in ('BUY', 'SELL'):
        sel = [e for e in obs if str(e.get('reason')) == reason and e['side'] == side]
        if len(sel) < 8: continue
        parts = []
        for h in (24, 72):
            m = score(sel, h)
            if not m: parts.append('n/a'); continue
            right = sum(1 for x in m if (x < 0) == (side == 'BUY')) / len(m) * 100
            parts.append(f"{sum(m)/len(m):+5.2f}%  {right:3.0f}% (n={len(m)})")
        print(f"{reason:24} {side:4} {len(sel):4d} | {parts[0]:28} | {parts[1]}")
# by owner for the two gates the owner trusts
print('\nprofit_guard and trend_deferred by bot (24h):')
for reason in ('profit_guard', 'trend_deferred'):
    for owner in sorted({e.get('owner') for e in obs}):
        for side in ('BUY', 'SELL'):
            sel = [e for e in obs if str(e.get('reason')) == reason and e['side'] == side and e.get('owner') == owner]
            m = score(sel, 24)
            if len(m) >= 8:
                right = sum(1 for x in m if (x < 0) == (side == 'BUY')) / len(m) * 100
                print(f"  {reason:16} {str(owner):14} {side:4} n={len(m):4d} mean move {sum(m)/len(m):+5.2f}%  block right {right:3.0f}%")
