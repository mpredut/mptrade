"""Rise entry (market buy after a rise of >= anchor in 60 min) under the exits the fleet really has:
take profit at +tp% (limit) inside a horizon, otherwise sold at the end of the horizon. Net of 0.20%."""
import sys
import numpy as np
from build_vdb import load

COST = 0.20; DAY = 1440; WINDOWS = (60, 240)

def episodes(c, anchor):
    n = len(c); trig = np.zeros(n, bool)
    for w in WINDOWS:
        mv = np.zeros(n); mv[w:] = (c[w:] / c[:-w] - 1) * 100
        trig |= mv >= anchor * np.sqrt(w / 60)
    out = []; prev = -10**9
    for i in np.flatnonzero(trig):
        new = i - prev > DAY; prev = i
        if new and i + 31 * DAY < n and i > 240: out.append(int(i))
    return out

def outcome(c, h, j, tp, horizon):
    entry = c[j + 1]
    if tp is not None:
        hit = np.flatnonzero(h[j + 2 : j + 2 + horizon] >= entry * (1 + tp / 100))
        if len(hit): return tp - COST
    return (c[j + 1 + horizon] / entry - 1) * 100 - COST

for spec in sys.argv[1:]:
    sym, anchor = spec.split(":"); anchor = float(anchor)
    d = load(sym); c, h = d["c"], d["h"]
    eps = episodes(c, anchor)
    print(f"\n== {sym} rise >= {anchor:g}%/60m: {len(eps)} episodes")
    for horizon, lab in ((DAY, "24h"), (3 * DAY, "72h"), (7 * DAY, "7d"), (30 * DAY, "30d")):
        cells = []
        for tp in (None, 1.5, 3.0, 5.0, 10.0):
            r = np.array([outcome(c, h, j, tp, horizon) for j in eps])
            name = "hold" if tp is None else f"tp{tp:g}"
            hit = "" if tp is None else f" hit {100 * np.mean(r == tp - COST):3.0f}%"
            cells.append(f"{name}: {r.mean():+5.2f}{hit} worst {r.min():+6.1f}")
        print(f"   {lab:>3s} | " + " | ".join(cells))
