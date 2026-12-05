import re, glob, json, calendar, time, os
T = '/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/snap/traces/'
num = r'([+-]?\$?[\d,]*\.?\d+)([KMB]?)'
def money(s):
    m = re.match(r'([+-]?)\$?([\d,]*\.?\d+)([KMB]?)', s)
    if not m: return None
    v = float(m.group(2).replace(',', '')) * {'': 1, 'K': 1e3, 'M': 1e6, 'B': 1e9}[m.group(3)]
    return -v if m.group(1) == '-' else v
rows = []
for f in sorted(glob.glob(T + '*.txt')):
    txt = open(f).read()
    m = re.search(r'TIMESTAMP_UTC:\s+(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', txt); lat = re.search(r'LATENCY_SEC:\s+([\d.]+)', txt)
    mode = re.search(r'PROMPT_MODE:\s+(\S+)', txt)
    t_end = calendar.timegm(time.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')); t_prompt = t_end - float(lat.group(1))
    prompt = txt.split('=== PROMPT ===', 1)[1].split('=== RESPONSE ===', 1)[0] if '=== RESPONSE ===' in txt else txt
    for sm in re.finditer(r'^\s*\* ([A-Za-z0-9_]+): Price=\$([\d,\.]+)(.*?)(?=^\s*\* [A-Za-z0-9_]+: Price=|\Z)', prompt, re.S | re.M):
        sym, px, body = sm.group(1), float(sm.group(2).replace(',', '')), sm.group(3)
        r = {'file': os.path.basename(f), 't_prompt': t_prompt, 'mode': mode.group(1) if mode else '', 'sym': sym, 'px': px}
        k = re.search(r'kinematics\(([^)]*)\)', body)
        if k:
            for key in ('vel_90s', 'acc_90s', 'vel_5m', 'acc_5m', 'vel_15m', 'acc_15m'):
                mm = re.search(key + r'=([+-]?[\d.]+(?:e[+-]?\d+)?)', k.group(1))
                if mm: r[key] = float(mm.group(1))
        b = re.search(r'bottom_6h\(([^)]*)\)', body)
        if b: r['bottom_6h'] = b.group(1)
        c = re.search(r'(?<![a-z_])spot_cvd_15m=([+-]?\$?[\d,\.]+[KMB]?)\[([^\]]*)\]', body)
        if c: r['spot_cvd_15m'] = money(c.group(1)); r['spot_cvd_src'] = c.group(2)
        rows.append(r)
json.dump(rows, open('/tmp/claude-1000/-home-predut-mptrade/4abffbe3-4c70-5e63-bc93-6b9fb6101a79/scratchpad/an/trace_rows.json', 'w'))
import collections
print(len(rows), collections.Counter(r['sym'] for r in rows))
print(collections.Counter((r['sym'], 'acc_5m' in r, 'bottom_6h' in r, 'spot_cvd_15m' in r) for r in rows))
for r in rows[:6]: print(r)
