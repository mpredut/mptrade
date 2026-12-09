# V-pattern database (research only)

Built on 5 Dec 2026 after the 01:05-01:10 EET flush (BTCUSDT 48.0k -> 42,000.00 -> 45k). The question: can the fleet
recognise the entry of a V (to sell quickly) and its bottom (to buy heavily)? Nothing here places orders or is imported
by the fleet.

## Where it lives

The database and the downloaded klines are on DEV, outside the repository: `~/exp/vpatterns/`
(`vdb.sqlite` 168 MB, `paths_<SYMBOL>.npz`, `data/<SYMBOL>_1m.npz`). This folder keeps the code and the result tables.

Source: Binance spot one-minute klines. BTCUSDT, ETHUSDT, SOLUSDT from 2021-01-01, ARBUSDT from 2023-03-23, TAOUSDT
from 2024-04-11, all to 2026-12-05 (3.1 M minutes for the long series).

## How to rebuild

    python fetch_1m.py BTCUSDT:2021-01-01 ETHUSDT:2021-01-01 ...     # paced public download
    python build_vdb.py BTCUSDT ETHUSDT ...                           # about 30 s per symbol
    python analyze_vdb.py / backtest_vdb.py / robust_vdb.py / plot_vdb.py  BTCUSDT ETHUSDT ...

## Tables

| table | rows | what one row is |
|---|---|---|
| `events` | 255,641 | the end of a zigzag swing (thresholds 1, 2, 3, 5%; legs up to 12 h): a low after a fall (`bottom`) or a high after a rise (`top`), labelled after the fact `V` / `partial` / `cliff` by how much of the leg was retraced, with the leg's speed, volume, taker flow, wick, sigma, kinematics and what followed |
| `entry_triggers` | 106,416 | a causal moment "the price just fell X% within N minutes" (eight sizes from 1% in 5 min to 8% in 4 h) and what followed |
| `bottom_candidates` | 364,958 | a new low inside a fall, followed by a higher close, with the features known at that minute; `is_bottom` marks the real bottom |

`paths_<SYMBOL>.npz` holds the one-minute closes from 120 minutes before to 240 minutes after every event of 2% or more.

Example: the flash V bottoms like the 5 Dec one (fall of 3% or more in at most 30 minutes, half of it recovered as fast;
1,379 of them):

    SELECT symbol, datetime(t_ext/1000,'unixepoch'), move_pct, leg_min, f60, f1440 FROM events
    WHERE kind='bottom' AND cls='V' AND move_pct>=3 AND leg_min<=30 AND t_rec50_min<=leg_min ORDER BY move_pct DESC;

## What the data says

Results are net of 0.20% per round trip. "Episode" means the first trigger after 24 hours without one, so a crash day
counts once; with every trigger counted the averages look two to five times better, because a crash day fires dozens of
triggers and the later, deeper ones dominate.

1. **Selling at the entry of the fall loses.** Sell at the trigger and buy back by any of six rules (after 4N minutes,
   a limit 0.5 / 1 / 2% lower, a 0.5 / 1% bounce off the low): per episode the mean is negative in 231 of 240
   symbol-size-rule cells (181 significantly) and never significantly positive; typically -0.1 to -0.8% per attempt,
   down to -1.6 to -2.3% on BTC, ETH, SOL when simply waiting 16 h after 8% in 4 h. Selling and rebuying 4N minutes
   later came out ahead in only 26-50% of episodes.
2. **The entry of a V cannot be told from an ordinary dip.** Only 11-18% of the 1%-in-5-minutes falls go 2% lower
   within 20 minutes (5-9% of the first ones of an episode). Fall size, volume, taker flow, velocity and acceleration at the trigger minute have rank
   correlations of at most 0.07 with the next 4N minutes.
3. **The bottom cannot be pinpointed, only tilted.** Inside a fall already 2-3% deep, each new low is the real bottom
   13-17% of the time. A strong first-minute bounce lifts that to 29-44%, a volume spike or a positive acceleration to
   21-30%. The 60 minutes after the best fifth earn +0.2 to +0.5% before costs.
4. **What did pay is buying big falls and holding about a day.** After 8% in 4 h, per episode, 24 h later: BTC +2.2%
   (median +3.2%, up 65%, 37 episodes), ETH +2.1% (80), SOL +2.3% (167), ARB +1.4% (111), TAO +0.4% (91, not
   significant). The +1.15% target is reached within 24 h in 94-97% of those cases against 82-89% for a random
   minute of the same year and volatility band. Small first falls (1% in 5 min, 2% in an hour) give nothing.
5. **A resting bid deeper in the same fall beats both the market buy and the confirmation.** A bid 2% under the trigger
   price fills in 20-70% of episodes; BTC then earns +2.0 to +2.6% in 24 h (up 64-73%) even after medium falls. Waiting
   for a 1% bounce before buying is no better than buying at the trigger.
6. **The tail is heavy.** The worst twentieth of the 24-hour trades lose 6-12%, the worst single ones 14-43%. In the
   2022 bear market the rebound after big falls was zero on BTC and ETH.
7. **The mirror patterns do not pay, except a sharp rise on small caps** (`vsignal_study.py`,
   `results/vsignal_study.txt`; per episode, net of 0.20%, against a same-year, same-volatility baseline).
   Selling into a sharp rise with a resting ask loses against holding on every symbol over 24 h (BTC -0.3 to
   -1.3%, ETH -0.4 to -2.0%, SOL -0.9 to -1.7%, ARB -0.9 to -4.6%). Buying a V once half or all of the fall is
   recovered has no edge, and after a full recovery it is negative on BTC (-1.3% after 24 h at a 3% fall, 78
   episodes) and ETH. Buying a sharp rise at market gives nothing on BTC (3% per hour: -0.20% after 24 h, 202
   episodes) and little on ETH and SOL, but paid on ARB from 6% per hour (+2.4% after 24 h, t 2.6, 68 episodes,
   positive in each of four years) and weakly on TAO from 8% (+4.0%, t 1.8, 26 episodes).
8. **The rise entry under the exits the fleet has, and on the owner's own data** (`rise_exits.py`,
   `prod_archive_study.py`, `results/rise_entry_checks.txt`). ARB at 6% with a take-profit inside 72 h, else
   sold at 72 h: +1.2% (take-profit 1.5%, hit 98%), +1.4% (3%), +2.5% (5%), against +4.8% held 72 h; the worst
   entry lost 19%. On the PROD archive of the traded pairs: ARBUSDC, 51 days, 5 episodes at 6%, +2.1% mean
   after 24 h with two at -7%; HYPEUSDC, 33 days, 3 episodes at 6% (-1.0%) and 8 at 4.5% (-1.4%). HYPE has no
   long history: 73 days of Binance 1-minute data give about zero at 4.5-6% and a loss at 3.5%, 190 days of
   Hyperliquid hourly candles +1.3% to +2.2% on 3 to 15 episodes. Its rise entry is armed without evidence
   of an edge.
9. **For the deep bid the exit is the lever, not a better fill** (`vx_exit_study.py`, `results/vx_exit_study.txt`,
   9 Dec 2026; fills of the rule as built, BTCUSDT 3%, ETHUSDT 4%, SOLUSDT 4.5%, and the traded pair BTCUSDC
   from 2024). Selling once the price is back where the fall started (about +5.8% from the fill on BTC, +8% on
   ETH, +8.8% on SOL), or at the market after 3 days, summed to +145 points on BTC, +121 on ETH, +266 on SOL and
   +61 on BTCUSDC; selling a quarter of the way back gave +52, +39, +110 and +31. Shares from 0.75 to 1.5 of
   that distance are a plateau. Limits of 1, 3, 7 and 30 days sum to 450, 532, 518 and 506 points over the three
   long series, but the worst fill is -11% on BTC at 3 days against -28% at 30. At 3 days 12 of the 56 BTC fills
   are closed at a loss, and 2022 on SOL and 2026 on BTC are negative years. A buyer at random minutes of the
   same turbulent days loses with the same exit (-43 points on BTC). Lifting the bid when the price comes
   close is the same as a shallower bid: on BTC the 24-hour total stays at +101 points for a lift of 0, 0.25 and
   0.5% while fills rise from 56 to 73, and the lots still open after 30 days grow with the fills (scripts
   `vx_reprice_*.py` in `~/exp/vpatterns/` on DEV). VExecutor places that exit since 9 Dec 2026
   (`VX_EXIT_VALIDITY_HOURS`).

Agrees with `offline/research/v_reversal/`: no timing edge at seconds to minutes; the size of the fall and the depth of
the bid are the lever.

## Method notes

- Zigzag lows are V-shaped partly by construction, so `events` is a catalogue, not evidence; `entry_triggers` and the
  causal subset of `bottom_candidates` (`depth_pct >= theta`) are.
- `robust_vdb.py` uses log returns and a baseline of all minutes of the same symbol, year and volatility band (20
  bands), because falls cluster in turbulent periods where an arithmetic mean is positive without any drift.
- Stars mark means whose 90% interval, resampled by calendar day, excludes zero.
