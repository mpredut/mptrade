"""Read-only: timeline of the flow, liquidation and order-book readings the AI prompt carried before and during the drop."""
import re, glob, os, datetime as dt
files = sorted(glob.glob('/home/predut/mptrade/logs/llm_traces/auto_cryptotrade_executor/2026-12-04_2[1-3]*.txt'))
def grab(block, pat, cast=float, default=None):
    m = re.search(pat, block)
    if not m: return default
    try: return cast(m.group(1).replace(',', ''))
    except Exception: return m.group(1)
def money(s):
    if s is None: return None
    m = re.match(r'([+-]?)\$?([0-9.]+)([KMB]?)', s.replace(',', ''))
    if not m: return None
    v = float(m.group(2)) * {'': 1, 'K': 1e3, 'M': 1e6, 'B': 1e9}[m.group(3)]
    return -v if m.group(1) == '-' else v
for sym in ('BTCUSDC', 'ARBUSDC', 'TAOUSDC'):
    print(f"\n== {sym}: time(EET) price | 15m% 1h% | taker | cvd15m cvd1h | liq15m long/short | OI 1h% | ob_imb | bid wall / ask wall")
    for f in files:
        name = os.path.basename(f); hh, mm = int(name[11:13]), int(name[13:15])
        t = (dt.datetime(2026, 12, 4, hh, mm) + dt.timedelta(hours=2)).strftime('%H:%M')
        txt = open(f, errors='ignore').read()
        i = txt.find(f'* {sym}: Price=')
        if i < 0: continue
        j = txt.find('\n  * ', i + 10); block = txt[i:j if j > 0 else i + 4000]
        px = grab(block, r'Price=\$([0-9.,]+)')
        m15 = grab(block, r'Trend: 15m=([+-][0-9.]+)%'); h1 = grab(block, r' 1h=([+-][0-9.]+)%')
        tr = grab(block, r'taker_ratio=([0-9.]+)')
        c15 = grab(block, r'cvd_15m=([+-]\$[0-9.,]+[KMB]?)', cast=str); c1h = grab(block, r'1h=tr:[0-9.]+/cvd:([+-]\$[0-9.,]+[KMB]?)', cast=str)
        ll = grab(block, r'realized_liq_15m\(long=(\$[0-9.,]+[KMB]?)', cast=str); ls = grab(block, r'short=(\$[0-9.,]+[KMB]?)', cast=str)
        oi = grab(block, r'oi_1h_chg=([+-][0-9.]+)%'); ob = grab(block, r'ob_imbalance=([0-9.]+)')
        bw = re.search(r'bid_wall=([0-9.]+) \((\$[0-9.,]+[KMB]?)', block); aw = re.search(r'ask_wall=([0-9.]+) \((\$[0-9.,]+[KMB]?)', block)
        print(f"  {t} {px:>10} | {m15 if m15 is not None else 'n/a':>6} {h1 if h1 is not None else 'n/a':>6} | {tr if tr is not None else 'n/a':>5} | {c15 or 'n/a':>9} {c1h or 'n/a':>9} | {ll or 'n/a':>8}/{ls or 'n/a':<8} | {oi if oi is not None else 'n/a':>6} | {ob if ob is not None else 'n/a':>5} | {(bw.group(1)+' '+bw.group(2)) if bw else 'n/a'} / {(aw.group(1)+' '+aw.group(2)) if aw else 'n/a'}")
