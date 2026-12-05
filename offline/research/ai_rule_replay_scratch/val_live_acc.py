import sys, json, time
sys.path.insert(0, '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an')
from lib import *
for rnd in range(4):
    for sym in ('BTCUSDC', 'TAOUSDC', 'ARBUSDC', 'HYPEUSDC'):
        try:
            live = json.load(open(R + f'cachedb/trends/24trend/live_{sym}.json'))
        except Exception as e:
            print(sym, 'no live', e); continue
        w = next((v for v in live.values() if isinstance(v, dict) and 'accel_5m_pct_min2' in v), None)
        if not w: print(sym, 'no accel in live', list(live.keys())); continue
        ts, px = load_px1s(R + f'cachedb/prices/cache_24_price_{sym}.jsonl')
        mine = accel_quadratic(ts, px, w['ts'] * 1000.0)
        print(f"{sym:9} live_ts_age={time.time()-w['ts']:4.1f}s live acc5m={w['accel_5m_pct_min2']:+.5f} vel5m={w.get('vel_5m_pct_min'):+.5f} | mine acc={mine[1]:+.5f} vel={mine[0]:+.5f} | n1s_last5m={(ts > w['ts']*1000-300000).sum()}")
    time.sleep(7)
