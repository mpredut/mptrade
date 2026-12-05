"""Plot the typical price path around a recognised sharp fall (research only; reads the V-pattern database).

One panel per symbol; one line per fall size; each line is the median path of the fall episodes of that size (the first
trigger after 24 hours without one, so a crash day counts once), indexed to the price at the trigger minute, from four
hours before to twenty-four hours after.

Usage: python plot_vdb.py BTCUSDT ETHUSDT ...   (writes after_fall_paths.png next to the database)
"""
import os, sys, sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build_vdb import load, DB

HERE = os.path.dirname(os.path.abspath(__file__))
BEFORE, AFTER, STEP = 240, 1440, 5
SIZES = (((5, 1.0), "1% in 5 minutes", "#257de0"), ((5, 2.0), "2% in 5 minutes", "#f47230"), ((240, 8.0), "8% in 4 hours", "#00b894"))
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def median_path(c, idx):
    cols = np.arange(-BEFORE, AFTER + 1, STEP)
    idx = idx[np.diff(idx, prepend=-10 ** 9) > AFTER]
    idx = idx[(idx - BEFORE >= 0) & (idx + AFTER < len(c))]
    m = c[idx[:, None] + cols[None, :]] / c[idx][:, None] - 1.0
    return cols / 60.0, np.median(m, axis=0) * 100.0, len(idx)


if __name__ == "__main__":
    symbols = sys.argv[1:]
    con = sqlite3.connect(DB)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    cols = 3
    rows = int(np.ceil((len(symbols) + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 4.1 * rows), sharex=True, sharey=True, facecolor=SURFACE)
    axes = np.atleast_2d(axes)
    flat = axes.ravel()
    for ax, s in zip(flat, symbols):
        d = load(s)
        c, t = d["c"], d["t"]
        trig = pd.read_sql("SELECT n_min, x_pct, t FROM entry_triggers WHERE symbol = ?", con, params=(s,))
        notes, ends = [], []
        for (n_min, x_pct), label, color in SIZES:
            g = trig[(trig["n_min"] == n_min) & (trig["x_pct"] == x_pct)].sort_values("t")
            x, y, n = median_path(c, ((g["t"].to_numpy() - t[0]) // 60000).astype(np.int64))
            ax.plot(x, y, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot([x[-1]], [y[-1]], "o", ms=8, color=color, mec=SURFACE, mew=2, zorder=4, clip_on=False)
            ends.append(float(y[-1]))
            notes.append(f"{n:,}")
        spot = sorted(range(len(ends)), key=lambda k: ends[k])          # end labels, pushed apart so they never overlap
        at = []
        for k in spot:
            at.append(max(ends[k], at[-1] + 0.62) if at else ends[k])
        for k, yy in zip(spot, at):
            ax.text(24.7, yy, f"{ends[k]:+.1f}%", va="center", ha="left", color=INK, fontsize=9.5)
        ax.set_xlim(-4.6, 28.6)
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        ax.set_title(f"{s[:-4]}   (episodes: {' / '.join(notes)})", loc="left", fontsize=10.5, color=INK)
        ax.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([-4, 0, 4, 8, 12, 16, 20, 24])
    for ax in axes[-1, :]:
        ax.set_xlabel("hours from the minute the fall is recognised")
    for ax in axes[:, 0]:
        ax.set_ylabel("price vs the trigger minute, %")
    for ax in flat[len(symbols):]:
        ax.axis("off")
    key = flat[len(symbols)]
    for k, (_, label, color) in enumerate(SIZES):
        key.plot([0.06, 0.20], [0.80 - 0.13 * k] * 2, color=color, lw=2, transform=key.transAxes, solid_capstyle="round")
        key.text(0.25, 0.80 - 0.13 * k, f"fall of {label}", transform=key.transAxes, va="center", color=INK, fontsize=10.5)
    key.text(0.06, 0.36, "Each line is the median path of the fall episodes\nof that size, 2021-2026 (TAO from 2024, ARB from\n"
                         "2023); a crash day counts once. Left of zero: the\nfall itself. Right of zero: what followed. The\n"
                         "number at the end is the median move after\n24 hours, before costs.", transform=key.transAxes, va="top", color=MUTED, fontsize=9.5)
    fig.suptitle("The rebound belongs to the big falls: after 8% in 4 hours the typical next day is up; after a 1% dip, almost nothing",
                 x=0.012, ha="left", fontsize=13.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(HERE, "after_fall_paths.png")
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    print(out)
