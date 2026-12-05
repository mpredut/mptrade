import json, time, sys
R = '/home/predut/mptrade/'
out = open('/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an/live_samples.jsonl', 'a')
seen = set()
t_end = time.time() + float(sys.argv[1])
while time.time() < t_end:
    for sym in ('BTCUSDC', 'TAOUSDC', 'ARBUSDC', 'HYPEUSDC'):
        try:
            live = json.load(open(R + f'cachedb/trends/24trend/live_{sym}.json'))
            ob = json.load(open(R + f'cachedb/telemetry/orderbook_depth_{sym}.json'))
        except Exception:
            continue
        w = next((v for v in live.values() if isinstance(v, dict) and 'accel_5m_pct_min2' in v), None)
        if not w or (sym, w['ts']) in seen:
            continue
        seen.add((sym, w['ts']))
        out.write(json.dumps({'sym': sym, 'ts': w['ts'], 'acc5m': w['accel_5m_pct_min2'], 'vel5m': w.get('vel_5m_pct_min'), 'px': w.get('current_price'),
                              'ob_ts': ob.get('ts'), 'spot_cvd_15m': ob.get('spot_cvd_15m_usd'), 'src': ob.get('spot_cvd_source')}) + '\n')
        out.flush()
    time.sleep(3)
