import sys, json, collections
SP = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/'
rr = {r['iid']: r for r in json.load(open(SP + 'an/replay_rows.json'))}
gp = {g['iid']: g for g in json.load(open(SP + 'an/gprof_rows.json')) if g['side'] == 'BUY'}
fills = sorted([r for r in rr.values() if r['fill_usd'] > 0], key=lambda r: r['t'])
tot = sum(r['fill_usd'] for r in fills); pnl = sum(r['pnl_now'] for r in fills)
good = lambda r: r.get('ret6h', r['mtm']) > 0.2
NAV = 17239.0
def sim(pct, gaming=True, use_gi=False):
    """gaming=True: the AI claims conf>=0.92 on every BUY (worst case). Override consumes the per-symbol
    24h budget; once exhausted the intent falls back to the guarded lane (real G_PROF 72h [+ GI vetoes])."""
    K = NAV * pct / 100; hist = collections.defaultdict(list); kept = {}
    for r in fills:
        g = gp[r['iid']]
        guarded_ok = g['gp72'] and not (use_gi and g['gi_veto'])
        used = sum(u for t, u in hist[r['sym']] if t > r['t'] - 86400)
        if gaming and used < K:
            k = min(r['fill_usd'], K - used); hist[r['sym']].append((r['t'], k))
            kept[r['iid']] = 1.0 if guarded_ok else k / r['fill_usd']
        else:
            kept[r['iid']] = 1.0 if guarded_ok else 0.0
    usd = sum(r['fill_usd'] * kept[r['iid']] for r in fills); p = sum(r['pnl_now'] * kept[r['iid']] for r in fills)
    gk = sum(r['fill_usd'] * kept[r['iid']] for r in fills if good(r)); btc = sum(r['fill_usd'] * kept[r['iid']] for r in fills if r['sym'] == 'BTCUSDC')
    return usd, p, gk, btc
print(f"actual: buys ${tot:,.0f}  P&L now {pnl:+,.0f}  good buys ${sum(r['fill_usd'] for r in fills if good(r)):,.0f}")
u, p, gk, b = sim(0, gaming=False); print(f"  honest AI (conf stays 0.86-0.90 -> everything guarded, G_PROF): buys ${u:,.0f} (BTC ${b:,.0f})  P&L now {p:+.0f}  good kept ${gk:,.0f}")
u, p, gk, b = sim(0, gaming=False, use_gi=True); print(f"  honest AI, G_PROF + GI vetoes:                                   buys ${u:,.0f} (BTC ${b:,.0f})  P&L now {p:+.0f}  good kept ${gk:,.0f}")
for pct in (10, 15, 20, 25):
    u, p, gk, b = sim(pct); print(f"  AI claims 0.92 on everything, override budget {pct}% NAV/symbol/24h: buys ${u:,.0f} (BTC ${b:,.0f})  P&L now {p:+.0f}  good kept ${gk:,.0f}")
