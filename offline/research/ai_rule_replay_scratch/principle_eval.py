import sys, json, collections, datetime as dt
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
rr = {r['iid']: r for r in json.load(open(SP + 'an/replay_rows.json'))}
gp = [g for g in json.load(open(SP + 'an/gprof_rows.json')) if g['side'] == 'BUY']
fills = [(rr[g['iid']], g) for g in gp if g['iid'] in rr and rr[g['iid']]['fill_usd'] > 0]
tot = sum(r['fill_usd'] for r, _ in fills); pnl = sum(r['pnl_now'] for r, _ in fills)
good = lambda r: r.get('ret6h', r['mtm']) > 0.2
print('confidence of AI BUY intents (all 79):', dict(sorted(collections.Counter(g['conf'] for g in gp).items())))
print('confidence of filled BUYs -> usd, P&L now, losing@6h share:')
for c in sorted({g['conf'] for _, g in fills}):
    s = [(r, g) for r, g in fills if g['conf'] == c]; u = sum(r['fill_usd'] for r, _ in s)
    print(f"   conf {c:.2f}: n={len(s):2d} usd={u:6.0f} P&L now={sum(r['pnl_now'] for r, _ in s):+5.0f} ({sum(r['pnl_now'] for r, _ in s)/u*100:+.1f}%) losing@6h={sum(r['fill_usd'] for r, _ in s if r.get('ret6h', r['mtm']) < 0)/u*100:.0f}%")
def rep(name, allow):
    a = [(r, g) for r, g in fills if allow(r, g)]; b = [(r, g) for r, g in fills if not allow(r, g)]
    ua = sum(r['fill_usd'] for r, _ in a); pa = sum(r['pnl_now'] for r, _ in a); p6 = sum(r['fill_usd'] * r.get('ret6h', r['mtm']) / 100 for r, _ in a)
    gc = sum(r['fill_usd'] for r, _ in b if good(r)); bad_a = sum(r['fill_usd'] for r, _ in a if r.get('ret6h', r['mtm']) < 0)
    btc = sum(r['fill_usd'] for r, _ in a if r['sym'] == 'BUSDC'.replace('B', 'BTC', 1))
    print(f"  {name:52} buys ${ua:6,.0f} ({ua/tot*100:3.0f}%; BTC ${btc:6,.0f})  P&L now {pa:+6.0f} (avoids {(pnl-pa)/pnl*100:3.0f}%)  @6h {p6:+5.0f}  allowed losing@6h {bad_a/ua*100 if ua else 0:3.0f}%  good cut ${gc:5,.0f}")
print(f"\nactual: buys ${tot:,.0f}  P&L now {pnl:+,.0f}")
for wh in (72, 24, 8):
    rep(f'all AI BUYs must pass G_PROF ({wh}h window)', lambda r, g, wh=wh: g[f'gp{wh}'])
rep('G_PROF(72h) + no GI VETO', lambda r, g: g['gp72'] and not g['gi_veto'])
rep('GI vetoes only (no G_PROF)', lambda r, g: not g['gi_veto'])
rep('for reference: current kinematic gate', lambda r, g: r['cur'][0])
rep('for reference: v1 kinematic gate', lambda r, g: r['v1'][0])
print('\nfilled BUYs that G_PROF(72h) would still ALLOW:')
for r, g in fills:
    if g['gp72']:
        print(f"   {dt.datetime.fromtimestamp(r['t']).strftime('%d %H:%M')} {r['sym']:8} ${r['fill_usd']:5.0f} @ {r['fill_px']:.5g} (ref sell {g['ref72'] if g['ref72'] else 'none'}; margin {g['diff72'] if g['diff72'] is not None else float('nan'):+.2f}%) ret6h={r.get('ret6h', r['mtm']):+.1f}% mtm={r['mtm']:+.1f}% GI={','.join(g['gi_veto'])}")
print('\nfilled GOOD buys (ret6h > +0.2%) that G_PROF(72h) would have blocked:')
for r, g in fills:
    if not g['gp72'] and good(r):
        print(f"   {dt.datetime.fromtimestamp(r['t']).strftime('%d %H:%M')} {r['sym']:8} ${r['fill_usd']:5.0f} @ {r['fill_px']:.5g} (ref sell {g['ref72']:.5g}; margin {g['diff72']:+.2f}% < 1.15%) ret6h={r.get('ret6h', r['mtm']):+.1f}%")
