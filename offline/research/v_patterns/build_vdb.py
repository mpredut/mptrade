"""Build the V-pattern database from 1-minute klines (research only; reads data/<SYMBOL>_1m.npz, writes vdb.sqlite).

Tables
  events             every zigzag swing end: a low after a fall (kind=bottom) or a high after a rise (kind=top), labelled
                     after the fact as V / partial / cliff by how much of the move was retraced, with features of the leg.
  entry_triggers     causal "a fall of X% within N minutes just happened" moments and what followed.
  bottom_candidates  causal candidate bottoms inside each fall (a new low of the leg followed by a higher close), labelled
                     true only for the real bottom, with the features known at that minute.
Paths (1-minute closes around each event of at least 2%) go to paths_<SYMBOL>.npz.

Usage: python build_vdb.py BTCUSDT ETHUSDT ...
"""
import os, sys, sqlite3, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DB = os.path.join(HERE, "vdb.sqlite")
THETAS = (1.0, 2.0, 3.0, 5.0)      # zigzag reversal thresholds, percent
MAX_LEG_MIN = 720                  # legs longer than 12 hours are trends, not V sides
ENTRY_COMBOS = ((5, 1.0), (5, 2.0), (15, 1.5), (15, 3.0), (60, 2.0), (60, 4.0), (240, 4.0), (240, 8.0))
CAND_THETAS = (2.0, 3.0)
DAY = 1440


def load(symbol):
    k = np.load(os.path.join(DATA, f"{symbol}_1m.npz"))["k"]
    t = k[:, 0].astype(np.int64)
    n = int((t[-1] - t[0]) // 60000) + 1
    idx = ((t - t[0]) // 60000).astype(np.int64)
    out = {}
    for name, col in (("o", 1), ("h", 2), ("l", 3), ("c", 4)):
        a = np.full(n, np.nan)
        a[idx] = k[:, col]
        out[name] = a
    c = pd.Series(out["c"]).ffill().to_numpy()
    for name in ("o", "h", "l"):
        out[name] = np.where(np.isnan(out[name]), c, out[name])
    out["c"] = c
    for name, col in (("qv", 5), ("tb", 6)):
        a = np.zeros(n)
        a[idx] = k[:, col]
        out[name] = a
    out["t"] = t[0] + np.arange(n, dtype=np.int64) * 60000
    out["gaps"] = n - len(t)
    return out


def zigzag(h, l, theta_pct):
    th = theta_pct / 100.0
    hl, ll = h.tolist(), l.tolist()
    piv_i, piv_k = [], []
    mode = 0
    hi, lo, hi_i, lo_i = hl[0], ll[0], 0, 0
    for i in range(1, len(hl)):
        hn, ln = hl[i], ll[i]
        if mode >= 0 and hn > hi:
            hi, hi_i = hn, i
        if mode <= 0 and ln < lo:
            lo, lo_i = ln, i
        if mode >= 0 and i > hi_i and ln <= hi * (1.0 - th):
            piv_i.append(hi_i); piv_k.append(1)
            mode, lo, lo_i = -1, ln, i
        elif mode <= 0 and i > lo_i and hn >= lo * (1.0 + th):
            piv_i.append(lo_i); piv_k.append(-1)
            mode, hi, hi_i = 1, hn, i
    return np.array(piv_i, dtype=np.int64), np.array(piv_k, dtype=np.int64)


def kinematics(c, win=6):
    """System formula (quadratic fit over `win` one-minute closes): velocity %/min at window end, acceleration %/min^2."""
    nf = float(win)
    u = np.arange(win) - 0.5 * (nf - 1.0)
    v1 = (nf * nf - 1.0) / 12.0
    d1 = nf * v1
    d2 = (nf * (nf * nf - 1.0) * (nf * nf - 4.0)) / 180.0
    s1 = np.convolve(c, u[::-1], mode="valid")
    s2 = np.convolve(c, (u * u - v1)[::-1], mode="valid")
    sc = 100.0 / c[: len(s1)]
    c1, c2 = sc * s1 / d1, sc * s2 / d2
    v = np.full(len(c), np.nan); a = np.full(len(c), np.nan)
    v[win - 1:] = c1 + c2 * (nf - 1.0)
    a[win - 1:] = 2.0 * c2
    return v, a


def round_dist_pct(px):
    """Distance in percent to the nearest round level (two leading digits: 42,000 for 42,180; 0.1200 for 0.1183)."""
    step = 10.0 ** (np.floor(np.log10(px)) - 1.0)
    return abs(px - np.round(px / step) * step) / px * 100.0


def build_symbol(symbol, con):
    d = load(symbol)
    t, h, l, c, qv, tb = d["t"], d["h"], d["l"], d["c"], d["qv"], d["tb"]
    n = len(c)
    cs_qv = np.concatenate(([0.0], np.cumsum(qv))); cs_tb = np.concatenate(([0.0], np.cumsum(tb)))
    r1 = np.zeros(n); r1[1:] = (c[1:] / c[:-1] - 1.0) * 100.0
    sig = pd.Series(r1).rolling(DAY, min_periods=DAY // 2).std().to_numpy()            # 1-minute sigma, trailing 24h, percent
    avgvol = np.full(n, np.nan); avgvol[DAY:] = (cs_qv[DAY:n] - cs_qv[: n - DAY]) / DAY   # trailing 24h volume per minute
    v5, a5 = kinematics(c)

    def vsum(cs, a, b):                      # sum over bars a..b inclusive
        return cs[b + 1] - cs[a]

    def fwd(i, hz):
        j = i + hz
        return (c[j] / c[i] - 1.0) * 100.0 if j < n else np.nan

    ev_rows, cand_rows, paths, path_ids = [], [], [], []
    for theta in THETAS:
        pi, pk = zigzag(h, l, theta)
        for j in range(1, len(pi)):
            p, b, kind = int(pi[j - 1]), int(pi[j]), int(pk[j])
            leg = b - p
            if leg < 1 or leg > MAX_LEG_MIN or p < DAY or b + DAY >= n:
                continue
            bottom = kind == -1
            start_px = h[p] if bottom else l[p]
            ext_px = l[b] if bottom else h[b]
            move = abs(ext_px - start_px) / start_px * 100.0
            span = abs(ext_px - start_px)

            def retrace(hz):
                e = min(b + hz, n - 1)
                if e <= b:
                    return np.nan
                return ((h[b + 1:e + 1].max() - ext_px) if bottom else (ext_px - l[b + 1:e + 1].min())) / span

            w = int(min(max(2 * leg, 15), MAX_LEG_MIN))
            rec_w = retrace(w)
            look = h[b + 1:b + 1 + DAY] if bottom else l[b + 1:b + 1 + DAY]
            def t_rec(frac):
                lvl = ext_px + frac * span if bottom else ext_px - frac * span
                hit = np.flatnonzero(look >= lvl) if bottom else np.flatnonzero(look <= lvl)
                return float(hit[0] + 1) if len(hit) else np.nan
            seg = r1[p + 1:b + 1] * (1.0 if bottom else -1.0)                  # adverse 1-minute moves are negative
            c5 = (c[p + 5:b + 1] / c[p:b - 4] - 1.0) * 100.0 * (1.0 if bottom else -1.0) if leg >= 5 else np.array([np.nan])
            a_last, b_last = max(p, b - 4), b
            rng = h[b] - l[b]
            wick = ((c[b] - l[b]) / rng if bottom else (h[b] - c[b]) / rng) if rng > 0 else np.nan
            sg = sig[p]
            cls = ("V" if rec_w >= 0.6 else "cliff" if rec_w < 0.3 else "partial") if rec_w == rec_w else "unknown"
            eid = f"{symbol}|{theta:g}|{'B' if bottom else 'T'}|{b}"
            ev_rows.append(dict(
                event_id=eid, symbol=symbol, theta=theta, kind="bottom" if bottom else "top", cls=cls,
                t_start=int(t[p]), t_ext=int(t[b]), start_px=start_px, ext_px=ext_px, move_pct=move, leg_min=leg,
                rec_frac_window=rec_w, window_min=w, rec_frac_leg=retrace(leg), rec_frac_60=retrace(60), rec_frac_240=retrace(240),
                t_rec50_min=t_rec(0.5), t_rec100_min=t_rec(1.0),
                worst_1m_pct=float(seg.min()), worst_5m_pct=float(np.nanmin(c5)),
                worst_5m_pos=float(np.nanargmin(c5) / max(len(c5) - 1, 1)) if leg >= 6 else np.nan,
                vol_ratio_leg=(vsum(cs_qv, p + 1, b) / leg) / avgvol[p] if avgvol[p] > 0 else np.nan,
                taker_buy_leg=vsum(cs_tb, p + 1, b) / max(vsum(cs_qv, p + 1, b), 1e-9),
                vol_ratio_last5=(vsum(cs_qv, a_last, b_last) / (b_last - a_last + 1)) / avgvol[p] if avgvol[p] > 0 else np.nan,
                taker_buy_last5=vsum(cs_tb, a_last, b_last) / max(vsum(cs_qv, a_last, b_last), 1e-9),
                taker_buy_next5=vsum(cs_tb, b + 1, b + 5) / max(vsum(cs_qv, b + 1, b + 5), 1e-9),
                wick_ratio=wick, round_dist_pct=float(round_dist_pct(ext_px)),
                ret_24h_before=(c[p] / c[p - DAY] - 1.0) * 100.0,
                ret_7d_before=(c[p] / c[p - 7 * DAY] - 1.0) * 100.0 if p >= 7 * DAY else np.nan,
                sigma_1m=sg, move_sigma=move / (sg * np.sqrt(leg)) if sg and sg > 0 else np.nan,
                vel5_at_ext=v5[b], acc5_at_ext=a5[b],
                hour_utc=int((t[b] // 3600000) % 24), weekday=int(((t[b] // 86400000) + 4) % 7),
                f15=fwd(b + 1, 15), f60=fwd(b + 1, 60), f360=fwd(b + 1, 360), f1440=fwd(b + 1, DAY),
            ))
            if theta >= 2.0 and b - 120 >= 0 and b + 241 <= n:
                paths.append((c[b - 120:b + 241] / ext_px - 1.0).astype(np.float32) * 100.0)
                path_ids.append(eid)
            if bottom and theta in CAND_THETAS:
                run_min = np.minimum.accumulate(l[p + 1:b + 1])
                new_low = np.flatnonzero(l[p + 1:b + 1] <= run_min) + p + 1
                for i in new_low:
                    i = int(i)
                    if i + 1 >= n or c[i + 1] <= c[i]:
                        continue
                    depth = (start_px - l[i]) / start_px * 100.0
                    ri = h[i] - l[i]
                    a5i = max(p, i - 4)
                    cand_rows.append(dict(
                        symbol=symbol, theta=theta, event_id=eid, t=int(t[i]), is_bottom=int(i == b),
                        depth_pct=depth, final_depth_pct=move, min_since_peak=i - p,
                        depth_sigma=depth / (sg * np.sqrt(i - p)) if sg and sg > 0 else np.nan,
                        vol_ratio_5=(vsum(cs_qv, a5i, i) / (i - a5i + 1)) / avgvol[p] if avgvol[p] > 0 else np.nan,
                        taker_buy_1=tb[i] / qv[i] if qv[i] > 0 else np.nan,
                        taker_buy_5=vsum(cs_tb, a5i, i) / max(vsum(cs_qv, a5i, i), 1e-9),
                        wick_ratio=(c[i] - l[i]) / ri if ri > 0 else np.nan,
                        bounce_next_pct=(c[i + 1] / l[i] - 1.0) * 100.0,
                        vel5=v5[i + 1], acc5=a5[i + 1], round_dist_pct=float(round_dist_pct(l[i])),
                        f15=fwd(i + 1, 15), f60=fwd(i + 1, 60),
                    ))
    pd.DataFrame(ev_rows).to_sql("events", con, if_exists="append", index=False)
    if cand_rows:
        pd.DataFrame(cand_rows).to_sql("bottom_candidates", con, if_exists="append", index=False)
    if paths:
        np.savez_compressed(os.path.join(HERE, f"paths_{symbol}.npz"), ids=np.array(path_ids), paths=np.vstack(paths))

    trig_rows = []
    hs = pd.Series(h)
    for n_min, x_pct in ENTRY_COMBOS:
        trail = hs.rolling(n_min, min_periods=n_min).max().to_numpy()
        drop = (trail - c) / trail * 100.0
        hit = np.flatnonzero((drop[1:] >= x_pct) & (drop[:-1] < x_pct)) + 1
        last = -10 ** 9
        look = 4 * n_min
        for i in hit:
            i = int(i)
            if i - last < n_min or i < DAY or i + max(look, DAY) + 1 >= n:
                continue
            last = i
            lows = l[i + 1:i + 1 + look]; highs = h[i + 1:i + 1 + look]
            trig_rows.append(dict(
                symbol=symbol, n_min=n_min, x_pct=x_pct, t=int(t[i]), px=c[i], drop_at_trigger=drop[i],
                further_drop_pct=(c[i] - lows.min()) / c[i] * 100.0, t_to_low_min=int(lows.argmin()) + 1,
                max_rebound_pct=(highs.max() / c[i] - 1.0) * 100.0,
                back_to_peak=int(highs.max() >= trail[i]),
                f_n=fwd(i, n_min), f_4n=fwd(i, look), f15=fwd(i, 15), f60=fwd(i, 60), f360=fwd(i, 360), f1440=fwd(i, DAY),
                ret_24h_before=(c[i] / c[i - DAY] - 1.0) * 100.0, sigma_1m=sig[i],
                vol_ratio_5=(vsum(cs_qv, i - 4, i) / 5.0) / avgvol[i] if avgvol[i] > 0 else np.nan,
                taker_buy_5=vsum(cs_tb, i - 4, i) / max(vsum(cs_qv, i - 4, i), 1e-9), vel5=v5[i], acc5=a5[i],
            ))
    if trig_rows:
        pd.DataFrame(trig_rows).to_sql("entry_triggers", con, if_exists="append", index=False)
    return len(ev_rows), len(cand_rows), len(trig_rows), n, d["gaps"]


if __name__ == "__main__":
    symbols = sys.argv[1:]
    con = sqlite3.connect(DB)
    for s in symbols:
        for tbl in ("events", "bottom_candidates", "entry_triggers"):
            try:
                con.execute(f"DELETE FROM {tbl} WHERE symbol = ?", (s,))
            except sqlite3.OperationalError:
                pass
        con.commit()
        t0 = time.time()
        ne, nc, nt, n, gaps = build_symbol(s, con)
        con.commit()
        print(f"{s}: {n} minutes ({gaps} filled gaps) -> events {ne}, bottom candidates {nc}, entry triggers {nt} in {time.time() - t0:.0f}s", flush=True)
    con.execute("CREATE INDEX IF NOT EXISTS ix_events ON events(symbol, theta, kind, cls)")
    con.commit(); con.close()
    print("DONE", flush=True)
