"""Read-only: what the deterministic gates say on ARBUSDC right now. Places nothing, writes nothing."""
import os, sys, io, contextlib, time
os.environ.setdefault("BINANCE_AUTO_START_WEBSOCKETS", "0")
os.chdir('/home/predut/mptrade'); sys.path.insert(0, '/home/predut/mptrade')
import order_guard, pricewindow as pw, cachetrend as ct
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
from intelligence.sentiment.collectors.guard_probe_collector import probe_deterministic_guards
gw = AutonomousIntentGateway(workspace_dir='/home/predut/mptrade', mode='shadow')
inst = gw.resolve_instrument('ARBUSDC', venue='binance')
px = gw._get_live_price(inst)
btc = gw._get_live_price(gw.resolve_instrument('BTCUSDC', venue='binance'))
print(f"ARB now={px:.6g} (cost 0.119497: {100*(px/0.119497-1):+.2f}%) | BTC now={btc:.6g}")
for side in ('SELL', 'BUY'):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try: verdict = inst.probe_entry_gates(side, px, spot_price=px)
        except Exception as e: verdict = f'error:{e}'
        try: wait = pw.should_wait_short_trend(ct.get_short_trend_manager(), side, 'ARBUSDC', short_trend_cls=ct.CacheShortTrendManager)
        except Exception as e: wait = f'error:{e}'
        try: w = order_guard.resolve_trade_weight('ARBUSDC', side, 'binance')
        except Exception as e: w = f'error:{e}'
    g = [l for l in buf.getvalue().splitlines() if l.startswith('[GUARD]') or 'BLOCKED' in l or 'Permitted' in l]
    print(f"{side}: probe={verdict or 'pass'} | GT_S wait={wait} | weight={w}")
    for l in g[:4]: print('     ', l[:230])
    try:
        pr = probe_deterministic_guards('ARBUSDC', side, px, venue='binance', now_ts=time.time(), allow_disk_cache=True)
        print('      intelligence probe:', pr.get('overall'), 'scale', pr.get('suggested_scale'), [f"{f.get('guard')}:{f.get('action')}({str(f.get('reason'))[:110]})" for f in pr.get('flags', [])])
    except Exception as e:
        print('      intelligence probe error', e)
# minimum SELL price that would pass the profit gate
lo, hi = px, px * 1.05
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ok_hi = inst.probe_entry_gates('SELL', hi, spot_price=px) is None
    if ok_hi:
        for _ in range(18):
            mid = (lo + hi) / 2
            if inst.probe_entry_gates('SELL', mid, spot_price=px) is None: hi = mid
            else: lo = mid
print(f"lowest SELL price the profit gate accepts: {hi:.5f} ({100*(hi/px-1):+.2f}% from now)" if ok_hi else "profit gate refuses SELL even at +5%")
