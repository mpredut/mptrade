import json, collections
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
rows = [r for r in json.load(open(SP + 'an/replay_rows.json')) if r['fill_usd'] > 0]
def agg(sel, label):
    usd = sum(r['fill_usd'] for r in sel)
    p6 = sum(r['fill_usd'] * r.get('ret6h', r['mtm']) / 100 for r in sel)   # P&L at +6h (mark-to-now if <6h old)
    pn = sum(r['pnl_now'] for r in sel)
    bad = sum(r['fill_usd'] for r in sel if r.get('ret6h', r['mtm']) < 0)
    print(f"  {label:34} n={len(sel):2d} usd={usd:7.0f}  P&L@6h={p6:+7.0f}  P&L_now={pn:+7.0f}  losing@6h: {bad:6.0f} usd ({(bad/usd*100 if usd else 0):3.0f}%)")
for sym in ('BTCUSDC', 'ARBUSDC', 'TAOUSDC', 'HYPEUSDC', 'ALL'):
    rr = [r for r in rows if sym == 'ALL' or r['sym'] == sym]
    print(f"\n== {sym}: filled AI BUYs 3-4 Dec ==")
    agg(rr, 'actual (no gate)')
    agg([r for r in rr if not r['v1'][0]], 'v1 (0d6293d7) BLOCKS')
    agg([r for r in rr if r['v1'][0]], 'v1 allows')
    agg([r for r in rr if not r['cur'][0]], 'current (ea642ae1) BLOCKS')
    agg([r for r in rr if r['cur'][0]], 'current allows')
    for why in ('cvd', 'reclaim', 'acc', 'deep'):
        agg([r for r in rr if r['cur'][0] and r['cur'][1] == why], f'   current allows via {why}')
