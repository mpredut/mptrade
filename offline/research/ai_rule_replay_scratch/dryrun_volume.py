"""Read-only: what the bots' existing volume guards (GO1, G_QLIMIT1) would allow right now. Places nothing, writes nothing."""
import os, sys, time, io, contextlib
os.environ.setdefault("BINANCE_AUTO_START_WEBSOCKETS", "0")
os.chdir('/home/predut/mptrade')
sys.path.insert(0, '/home/predut/mptrade')
import order_guard
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
gw = AutonomousIntentGateway(workspace_dir='/home/predut/mptrade', mode='shadow')
now = time.time()
for sym, ven in (('BTCUSDC', 'binance'), ('TAOUSDC', 'binance'), ('ARBUSDC', 'binance'), ('HYPEUSDC', 'hyperliquid')):
    try:
        inst = gw.resolve_instrument(sym, venue=ven)
        if inst is None:
            print(sym, 'instrument not resolved'); continue
        px = gw._get_live_price(inst)
        for side in ('BUY', 'SELL'):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                w = order_guard.resolve_trade_weight(sym, side, ven)
                orders = inst.orders(side, 86400.0) or []
            traded = 0.0
            for o in orders:
                _ts, q, p = order_guard._order_ts_qty_price(o)
                traded += q * p
            print(f"{sym:9} {side:4} px={px:.6g} weight={w} filled_24h={len(orders):3d} (GO1 cap 30) traded_24h=${traded:,.0f}")
            for free in (1000.0, 2500.0, 5000.0):
                total = traded + free
                cap = total * min(1.0, w or 0.0)
                print(f"           free=${free:,.0f}: G_QLIMIT1 24h cap=${cap:,.0f} remaining=${max(0.0, cap - traded):,.0f}")
    except Exception as e:
        import traceback; traceback.print_exc(); print(sym, 'ERROR', e)
