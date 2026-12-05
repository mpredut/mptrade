import sys, json, datetime as dt
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
import gprof_replay as G
from lib2 import Sym, VENUE
S = {s: Sym(s) for s in VENUE}
its = [x for x in json.load(open(G.SNAP + 'auto_order_intents_state.json')) if x.get('timestamp', 0) >= G.T0 and x.get('symbol') in VENUE and x.get('decision') == 'SELL']
its.sort(key=lambda x: x['timestamp'])
print(f"{'time':8} {'sym':8} conf urg    {'px':>8} | G_PROF sell (hybrid, 14d): ref, margin | fwd 6h after sell (negative = good sell) | now")
for x in its:
    t_ms = int(x['timestamp'] * 1000); px = x.get('limit_price') or x.get('requested_price') or x.get('reference_price')
    ok, ref, diff = G.gprof(x['symbol'], 'SELL', px, t_ms, 336, mode='hybrid')
    s = S[x['symbol']]; o = s.fwd(t_ms, 6); now = (s.k_c[-1] / px - 1) * 100
    ep = x.get('execution_payload') or {}
    print(f"{dt.datetime.fromtimestamp(x['timestamp']).strftime('%d %H:%M')} {x['symbol']:8} {x.get('confidence'):.2f} {str(x.get('urgency'))[:6]:6} {px:>8.5g} | {'ok  ' if ok else 'VETO'} ref={'none' if ref is None else f'{ref:.5g}'} {'' if diff is None else f'{diff:+.2f}%':>8} | {(o[0]/px-1)*100 if o else float('nan'):+6.1f}% (low {(o[1]/px-1)*100 if o else float('nan'):+.1f}%) | {now:+.1f}%  status={x['status'][:8]} usd={x.get('suggested_notional_usd')}")
