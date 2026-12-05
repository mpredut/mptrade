"""Read-only dry run of the new AI lane inputs against live PROD caches (no order is placed, nothing is written)."""
import os, sys, time, io, contextlib
os.environ.setdefault("BINANCE_AUTO_START_WEBSOCKETS", "0")
WT = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/wth'
os.chdir('/home/predut/mptrade')
sys.path.insert(0, WT)
from orchestratorTrade.autonomous_intent_gateway import AutonomousIntentGateway
gw = AutonomousIntentGateway(workspace_dir='/home/predut/mptrade', mode='shadow')
gw.guard_override_min_confidence = 0.92; gw.risk_budget_nav_pct = 30.0
print('conf-loaded lanes:', gw.guard_override_min_confidence, gw.risk_budget_nav_pct, '| cache_dir', gw.cache_dir)
now = time.time()
for sym, ven in (('BTCUSDC', 'binance'), ('TAOUSDC', 'binance'), ('ARBUSDC', 'binance'), ('HYPEUSDC', 'hyperliquid')):
    try:
        inst = gw.resolve_instrument(sym, venue=ven)
        if inst is None: print(sym, 'instrument not resolved'); continue
        px = gw._get_live_price(inst)
        out = []
        for label, side, p in (('BUY near spot', 'BUY', px * 0.999), ('BUY deep -2%', 'BUY', px * 0.98), ('SELL at spot', 'SELL', px)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                verdict = gw._probe_ai_entry_gates(inst, side, p, px)
            guard_line = next((l for l in buf.getvalue().splitlines() if l.startswith('[GUARD]')), '')
            out.append(f"{label}: {verdict or 'pass'}")
            print(f"  {sym:9} {label:14} @ {p:.6g} -> {verdict or 'pass':16} {guard_line[:150]}")
        b = gw._resolve_symbol_risk_budget(inst, px, now)
        print(f"  {sym:9} risk budget: {b}")
    except Exception as e:
        import traceback; traceback.print_exc(); print(sym, 'ERROR', e)
