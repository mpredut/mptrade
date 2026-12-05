"""Read-only: current prices for the two symbols sold on the override lane today."""
import os, sys
os.environ.setdefault("BINANCE_AUTO_START_WEBSOCKETS", "0")
os.chdir('/home/predut/mptrade'); sys.path.insert(0, '/home/predut/mptrade')
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
gw = AutonomousIntentGateway(workspace_dir='/home/predut/mptrade', mode='shadow')
for sym, ref in (('BTCUSDC', 51181.45), ('TAOUSDC', 169.85)):
    inst = gw.resolve_instrument(sym, venue='binance')
    px = gw._get_live_price(inst)
    print(f"{sym} now={px:.6g} sold_at={ref} move_since_sell={100.0 * (px / ref - 1.0):+.2f}%")
