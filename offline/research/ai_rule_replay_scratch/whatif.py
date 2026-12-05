import json, collections, datetime as dt
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
rows = sorted([r for r in json.load(open(SP + 'an/replay_rows.json')) if r['fill_usd'] > 0], key=lambda r: r['t'])
tot_usd = sum(r['fill_usd'] for r in rows); tot_pnl = sum(r['pnl_now'] for r in rows); tot_p6 = sum(r['fill_usd'] * r.get('ret6h', r['mtm']) / 100 for r in rows)
print(f"actual: fills ${tot_usd:,.0f}  P&L now {tot_pnl:+,.0f}  P&L@6h {tot_p6:+,.0f}")
def report(name, kept_frac):
    """kept_frac: dict iid -> fraction of the fill kept (0..1)"""
    usd = sum(r['fill_usd'] * kept_frac[r['iid']] for r in rows); pnl = sum(r['pnl_now'] * kept_frac[r['iid']] for r in rows)
    p6 = sum(r['fill_usd'] * kept_frac[r['iid']] * r.get('ret6h', r['mtm']) / 100 for r in rows)
    good_cut = sum(r['fill_usd'] * (1 - kept_frac[r['iid']]) for r in rows if r.get('ret6h', r['mtm']) > 0.2)
    print(f"  {name:58} buys ${usd:7,.0f} ({usd/tot_usd*100:3.0f}%)  P&L now {pnl:+6.0f} (avoids {tot_pnl-pnl:+5.0f} = {(tot_pnl-pnl)/tot_pnl*100:3.0f}%)  P&L@6h {p6:+5.0f}  good buys cut ${good_cut:5,.0f}")
report('current code ea642ae1 (block)', {r['iid']: 1.0 if r['cur'][0] else 0.0 for r in rows})
report('v1 0d6293d7 (block when acc<0.04)', {r['iid']: 1.0 if r['v1'][0] else 0.0 for r in rows})
report('probe: acc<0.04 near-spot -> 25% size (no cvd/reclaim bypass)', {r['iid']: 1.0 if r['v1'][0] else 0.25 for r in rows})
report('probe: current-gate fail -> 25% size', {r['iid']: 1.0 if r['cur'][0] else 0.25 for r in rows})
# daily BUY cap kept at $20k enforce (rolling 24h, all symbols, fills only)
def cap_sim(cap):
    kept = {}; hist = []
    for r in rows:
        used = sum(u for t, u in hist if t > r['t'] - 86400)
        k = max(0.0, min(r['fill_usd'], cap - used)); kept[r['iid']] = k / r['fill_usd']; hist.append((r['t'], k))
    return kept
for cap in (20000, 15000, 10000):
    report(f'rolling-24h AI BUY cap ${cap:,} enforce (all symbols)', cap_sim(cap))
# per-symbol underwater add budget: adds while spot < avg cost of own AI buys (24h) limited to K usd / 24h
def uw_sim(K):
    kept = {}; hist = collections.defaultdict(list)
    for r in rows:
        h = [(t, u, px) for t, u, px in hist[r['sym']] if t > r['t'] - 86400]
        cost = sum(u for _, u, _ in h); qty = sum(u / px for _, u, px in h)
        avg = cost / qty if qty else None
        under = avg is not None and r['spot'] < avg
        used = sum(u for t, u, px in h if True) if under else 0.0
        k = r['fill_usd'] if not under else max(0.0, min(r['fill_usd'], K - used))
        kept[r['iid']] = k / r['fill_usd']
        if k > 0: hist[r['sym']].append((r['t'], k, r['fill_px']))
    return kept
for K in (3000, 5000, 8000):
    report(f'per-symbol underwater add budget ${K:,}/24h', uw_sim(K))
