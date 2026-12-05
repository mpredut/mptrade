"""Path-dependent check: AI BUYs must pass the real G_PROF; blocked AI buys are removed from the
order history that later G_PROF evaluations see (bots/manual/AI-sell fills kept as they happened)."""
import sys, json, collections, datetime as dt
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
import gprof_replay as G
import order_guard as og
from botcore import profit_diff_pct
SP = G.SP
rr = {r['iid']: r for r in json.load(open(SP + 'an/replay_rows.json'))}
its = {x['intent_id']: x for x in json.load(open(G.SNAP + 'auto_order_intents_state.json'))}
buys = sorted([r for r in rr.values()], key=lambda r: r['t'])
# order ids of AI BUY intents in the 2-day window (to be removed from history unless allowed)
ai_oid = {}
for iid, r in rr.items():
    x = its[iid]; oid = str((x.get('execution_payload') or {}).get('orderId') or '')
    ai_oid[iid] = oid
removed = set()
class P:
    def __init__(self, t_ms): self.t = t_ms
    def get_orders(self, symbol, side, window_s):
        lo = self.t - window_s * 1000.0
        return [o for o in G.flat.get((symbol, side), []) if lo <= o['time'] < self.t and o['orderId'] not in removed]
def gp(symbol, px, t_ms, wh=72):
    p = P(t_ms); recent = p.get_orders(symbol, 'SELL', wh * 3600.0)
    ref = og._resolve_window_ref_from_orders(p, symbol, 'BUY', wh * 3600.0, recent, eff_mode='strict') if recent else None
    return (True, None) if ref is None else (profit_diff_pct('BUY', px, ref) >= 1.15, ref)
kept_usd = kept_pnl = 0.0; n_ok = 0; btc = 0.0
for r in buys:
    ok, ref = gp(r['sym'], r['lim'], int(r['t'] * 1000))
    if ok:
        n_ok += 1
        if r['fill_usd'] > 0:
            kept_usd += r['fill_usd']; kept_pnl += r.get('pnl_now', 0.0); btc += r['fill_usd'] * (r['sym'] == 'BTCUSDC')
    elif ai_oid[r['iid']]:
        removed.add(ai_oid[r['iid']])
tot = sum(r['fill_usd'] for r in buys); pnl = sum(r.get('pnl_now', 0.0) for r in buys)
print(f"sequential G_PROF(72h): intents allowed {n_ok}/{len(buys)}; fills kept ${kept_usd:,.0f} of ${tot:,.0f} (BTC ${btc:,.0f}); P&L now {kept_pnl:+,.0f} vs {pnl:+,.0f}")
