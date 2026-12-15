# tradeall entries on long history (15 Dec 2026)

Question (owner, 15 Dec 2026): do tradeall's BUY signals make money, by signal and by market state, and what
would a per-symbol exposure cap or a cash reserve do on a wallet shared with VExecutor. Research only; nothing
here is read by the live fleet. Run on DEV; the data (`~/exp/tradeall_entries/out`) is not in git.

## Scripts

- `signals.py SYMBOL FIRST_MONTH LAST_MONTH TAG [--primary] [--days A,B]`: public Binance 1-second klines
  (data.binance.vision) through the real `PriceWindow` / `WindowAnalyzer`, `tradeall.TrendState`,
  `logic_small()`, `logic()` and `cachetrend.KalmanStateTracker`, in the order of the live
  `TrendCoordinator.evaluate()`. `track_and_place_order` is replaced by a recorder, so every attempt is written
  with its reason, the Kalman trend and the trend it belongs to. About 2,000-4,000 seconds of market per second
  of CPU; the whole history took 5.5 hours on the four DEV cores.
- `validate.py order_outcomes_<date>.log ...`: the replayed attempts against tradeall's real ones.
- `entries.py SYMBOL:tags ...`: outcome of every attempt that passes the Kalman gate and the per-trend limit,
  by signal, by 72h / 7d trend and by year, beside random entries in the same state.
- `portfolio.py SYMBOL:tags[:fall_pct:fall_usd] ...`: one 17,000 USD wallet, tradeall's quantity rule, the 48h
  BUY profit gate, nothing sold at a loss, VExecutor's deep bid on the same cash; scenarios for the entry
  filters, the per-symbol cap (cost of the open lots against NAV), the cash reserve and the sizing.

## Fidelity

Against the real attempts of 11-14 Dec 2026 (`logger/order_outcomes_<date>.log`), within 60 seconds: BTC 277
real / 290 replayed, 70-76% matched; TAO 230 / 223, 59-67%; ARB 267 / 260, 47-74%. Counts and the mix of
signals agree; the exact second does not for a part of them (ARB moves in 0.1% ticks and the live feed is not
the trade tape). Good for statistics over years, not for an order-by-order replay.

Not modelled: the other bots and the AI, the 24h quantity budget by the real long trend (the live weight comes
from priceAnalysis; the simulation keeps its levels 0.9 / 0.15 / 0.05 on a 7-day trend proxy), the intelligence
guards, unfilled limit orders, HYPE (no Binance history). The portfolio numbers show direction and size of an
effect, not a forecast of the account.

## Results

Entries (`results/entries_2026-12-15.txt`; BTC from 2022, ARB from Apr 2023, TAO from May 2024; 171k attempts;
sold at +1.15% inside 72h else marked at 72h, before fees of about 0.2% a round trip):

| 72h trend at the entry | tradeall signals | random entries |
|---|---|---|
| DOWN | +0.15% | -0.09% |
| FLAT | -0.06% | -0.14% |
| UP | +0.14% | -0.05% |
| all | +0.09% | -0.10% |

The signals beat random entries by about 0.2 points in every state and come out near zero after fees. The
finding of 10 Dec on one falling quarter (buys in a rise lost 5.4%) does not hold over years: UP equals DOWN,
2025 favoured DOWN and 2026 UP. No signal stands out; `kalman_primary_up` (BTC) is the weakest (0.0, -0.20%
after a fall). About 95% of the entries reach +1.15% inside 30 days; the rest brings the mean to zero.
There is no support for "buy only after a fall" or for switching one signal off.

Portfolio (`results/portfolio_*_2026-12-15.txt`, limit exit, return of the 17,000 USD):

| scenario | BTC + ARB + TAO, May 2024 - Dec 2026 | BTC + ARB, Apr 2023 - Dec 2026 | BTC, 2022 - 2026 |
|---|---|---|---|
| equal-weight hold | -59.6% | -14.0% | +9.8% |
| tradeall as it sizes today | -84.2% | -73.7% | -14.5% |
| only after a fall | -63.9% | -82.2% | +33.1% |
| reserve 20% of NAV in cash | -66.9% | -62.7% | -11.2% |
| cap 35% of NAV a symbol | -40.6% | -5.2% | +37.9% |
| cap 25% | -16.2% | +3.5% | +32.6% |
| cap 20% | -5.7% | +13.4% | +31.8% |
| tradeall off, VExecutor alone | +19.1% | +15.1% | +23.2% |

Without a cap the bot sizes from the free cash, so it ends fully invested (cash under 10% of NAV 77-95% of the
time) and the account follows the coin that fell most: ARB and TAO lost about 90% in the period and nothing is
sold at a loss. Entry filters, the sizing variants and a cash reserve alone do not change that. The cap does,
and it also keeps VExecutor funded: its bids earned 174 USD of a possible 3,253 beside the uncapped tradeall
and 2,848-3,130 with a cap of 20-25%. On BTC alone tradeall under a cap added about 9-15 points to VExecutor
over five years; with the two altcoins it subtracted in every variant.
