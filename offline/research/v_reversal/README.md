# V-reversal research module (research only, not wired into the fleet)

Question: can a module that watches speed and acceleration buy the bottom of a flush (V with the point
down) and sell the top of a blow-off (inverted V), with our real order latency and fees?

Answer on the data collected so far (5 Nov - 5 Dec 2026): no. See "Result" at the bottom.

## Files
- `fetch_1s.py`   - downloads public Binance spot 1-second klines into `data/SYMBOL_1s.npz` (no credentials).
- `vsensors.py`   - loader, kinematics (production quadratic-fit formula), past-only "huge" thresholds,
                    series mirror (inverted V) and the sign-flip placebo.
- `vdetect.py`    - the detectors (BUY side; run on the mirrored series for SELL), the resting bid and the
                    armed round-level bid.
- `vbacktest.py`  - execution model, exits, in-sample/out-of-sample split, per-day clustered statistics.
- `summarize.py`  - one condensed table per results JSON (out-of-sample, both latencies, hindsight-best cell).
- `byday.py`      - out-of-sample trades per day and inside a chosen episode.
- `eventstudy.py` - detection quality without any trading rule: further fall after a signal, share of true
                    V bottoms flagged, how early and at what premium over the bottom.
- `casestudy.py`  - every signal of every detector inside a chosen window, with +2 s / +9 s fills.
- `explore.py`    - sensor readings around a chosen second, as multiples of their "huge" thresholds.
- `data/`         - BTCUSDT 30 days, TAOUSDT and ARBUSDT 14 days, one row per second.
- `results/`      - outputs of the runs quoted in the report.

## How to run (from this folder, with the project interpreter, one process at a time)
```
PY=/home/predut/mptrade/.venv/bin/python
$PY fetch_1s.py BTCUSDT 30                      # about 2,600 public requests, paced at 0.22 s
$PY -W ignore vbacktest.py data/BTCUSDT_1s.npz --out results/BTCUSDT.json > results/BTCUSDT.txt
$PY -W ignore vbacktest.py data/BTCUSDT_1s.npz --placebo --out results/BTCUSDT_placebo.json
$PY -W ignore vbacktest.py data/BTCUSDT_1s.npz --fill close --out results/BTCUSDT_fillclose.json
$PY summarize.py results/BTCUSDT.json results/BTCUSDT_placebo.json
$PY byday.py data/BTCUSDT_1s.npz results/BTCUSDT_trades.npz "2026-12-05 00:30"
$PY -W ignore eventstudy.py data/BTCUSDT_1s.npz 6
$PY -W ignore casestudy.py data/BTCUSDT_1s.npz "2026-12-05 01:05" "2026-12-05 01:11" 0
$PY -W ignore explore.py data/BTCUSDT_1s.npz "2026-12-05 01:09:00" 150 90 5
```

## Conventions
- Velocity is %/min at the end of the window, acceleration %/min^2, from a quadratic fit over the last
  15, 30, 90 or 300 one-second closes (same formula as `pricewindow.calculate_acceleration`).
- "Huge" means beyond a quantile of the same quantity over the previous 24 hours, refreshed every 30
  minutes from past data only. Three levels: top 0.1%, top 0.03%, top 0.01% (level index 0, 1, 2).
- Detectors: `accel_down_15`, `accel_down_30` (huge downward acceleration), `fall_braking` (huge 90 s fall
  whose 30 s fit is braking to a stop), `short_turn` (30 s already rising while 5 min still hugely down),
  `climax_absorb` (huge 2-minute drop, volume climax, takers still selling, price no longer falling),
  `round_touch` (huge drop into a round level), `big_drop_120`, `big_drop_300` (plain magnitude),
  `resting_bid` (maker bid m times the usual 5-minute move below the 30-second-old price),
  `armed_round_bid` (maker bid just above the next round level, armed by a huge 2-minute drop),
  `random_entry` (random seconds through the same execution: the pure cost baseline).
- Execution: a signal at second i fills at i+1 ("ideal") or at i+2..i+9 ("real", drawn per order). Market
  BUY fills at the high of the fill second, market SELL at its low (`--fill close` uses the close: optimistic).
  Fee 7.5 bps per side. Take-profit is a resting limit; stop-loss is a market order with the same latency.
- Exits: hold 30 s / 2 min / 5 min / 15 min / 60 min; TP/SL 0.5/0.5, 1/0.5, 1/1, 2/1 %; kinematic exit.
- SELL side: the same detectors on the mirrored series; reported as the price move in the seller's favour
  after the signal, without fees (spot cannot short).
- The threshold level is chosen on the first 60% of the data (5-minute hold, real latency); the numbers that
  matter are the out-of-sample ones. Events are de-duplicated (one per 5 minutes per detector) and standard
  errors are clustered by UTC day.
- Placebo: every 1-second return gets a random sign (volatility clustering kept, direction destroyed).

## Result (30 days BTCUSDT, 14 days TAOUSDT and ARBUSDT)
- No detector earns money after fees out of sample, at 1 s or at 2-9 s latency, on any of the three
  symbols. With the level chosen in-sample, every detector with at least 8 out-of-sample trades is
  negative at every fixed holding time, mostly below the random-entry cost baseline (about -16 bps per
  round trip).
- Across the whole grid (detector x level x exit, at least 8 trades), out of sample with 2-9 s latency:
  BTC 2 of 230 cells positive, TAO 3 of 140, ARB 5 of 150, none beyond 2 standard errors. The placebo run
  (direction destroyed) has 16 of 210 positive cells and a larger best cell, so the few positive cells
  are noise.
- In-sample the detectors beat the random baseline in about two thirds of the cells, by a few bps, still
  below zero after fees; out of sample (a falling market ending in the 5 Dec crash) that disappears.
- The sensors do see the bottoms: 50-70% of true V bottoms are flagged within a minute. But only 5-35% of
  the signals belong to a true V; the others are followed by a further fall. During the 5 Dec slide the
  same signal fired 11-15 times in 30 minutes, the first one 13-20% above the final low.
- Thin pairs (TAO, ARB, and the USDC pairs even more) have a tick of 7-10 bps, so the fills modelled here
  are optimistic for them.
