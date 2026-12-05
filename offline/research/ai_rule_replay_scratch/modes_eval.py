import sys, json
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
import gprof_replay as G
rr = [r for r in json.load(open(G.SP + 'an/replay_rows.json')) if r['fill_usd'] > 0]
tot = sum(r['fill_usd'] for r in rr); pnl = sum(r['pnl_now'] for r in rr)
good = lambda r: r.get('ret6h', r['mtm']) > 0.2
gtot = sum(r['fill_usd'] for r in rr if good(r))
print(f"actual AI BUY fills ${tot:,.0f}, P&L now {pnl:+,.0f}, good buys ${gtot:,.0f}")
for label, mode, wh in (('dynamic/strict 72h (venue default for AI today if guarded)', 'strict', 72), ('last, 14d (buy >=1.15% below last sell)', 'last', 336),
                        ('hybrid, 14d (tradeall/rtrade bots)', 'hybrid', 336), ('average, 14d', 'average', 336), ('strict, 14d', 'strict', 336)):
    a = [r for r in rr if G.gprof(r['sym'], 'BUY', r['lim'], int(r['t'] * 1000), wh, mode=mode)[0]]
    ua = sum(r['fill_usd'] for r in a); pa = sum(r['pnl_now'] for r in a)
    print(f"  G_PROF {label:58} allows ${ua:6,.0f} ({ua/tot*100:3.0f}%; BTC ${sum(r['fill_usd'] for r in a if r['sym']=='BTCUSDC'):6,.0f})  P&L now {pa:+6.0f}  good buys kept ${sum(r['fill_usd'] for r in a if good(r)):5,.0f}/{gtot:,.0f}  losing@6h among allowed {sum(r['fill_usd'] for r in a if r.get('ret6h', r['mtm'])<0)/ua*100 if ua else 0:.0f}%")
