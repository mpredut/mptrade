# Stop-loss timing (research only)

Written on 7 Dec 2026 after the AI executor stopped out TAOUSDC at 152.10 at 16:34:47 EET, three minutes after the
day's low (151.40) and four minutes after the US cash open; the price was at 157.20 an hour later. The plan was a
BUY at 158.40 with the stop at 152.20. The questions: would another exit rule have done better, and is the stop-loss
itself worth keeping? Nothing here places orders or is imported by the fleet.

## Data

Public Binance spot one-minute klines, downloaded with `../v_patterns/fetch_1m.py` into `../v_patterns/data/`
(on DEV: `~/exp/vpatterns/data`). BTCUSDT, ETHUSDT, SOLUSDT from 2021-01-01, ARBUSDT from 2023-03-23, TAOUSDT from
2024-04-11, all to 2026-12-05. `real_plans.py` uses the USDC pairs from 2026-11-15 to 2026-12-07 in `data/` and
`ai_intents.json`, the AI's executed crypto intents with their ledger fills (`extract_ai_intents.py`, run on PROD;
both stay out of git). HYPEUSDC trades on Hyperliquid; the Binance HYPEUSDT series stands in for it.

## Scripts

    python touch_vs_close.py SYMBOL [first_day] [latency_min]   # stop at the touch, on a closed bar, or never
    python post_flush.py SYMBOL [first_day] [margin_pct]        # what the price does after a sharp fall stops
    python us_open.py SYMBOL [first_day] [margin_pct]           # the same, in the first minutes after the US cash open
    python v_rebound.py SYMBOL [first_day] [margin_pct]         # a strong upward speed right after a sharp fall
    python extract_ai_intents.py [repo_root]                    # on PROD: writes ai_intents.json
    python real_plans.py                                        # replay of the AI's real BUY plans and stop-loss sells

Speed is the system's quadratic fit over a five-minute window (six one-minute closes); "sharp" is the live rule,
a speed at or under minus one profit margin per window (1.15% / 5 min = 0.23% per minute). Intervals are 90%, from
resampling whole entry days. Outputs are in `results/`.

## What the data says

**Stop at the touch against a closed bar** (`results/touch_vs_close.txt`). A long is opened every 15 minutes with a
stop 2.5%, 3% or 4% under the entry; when the stop is touched each rule is followed for 24 hours. With a 3% stop
about 330,000 entries are touched across the five symbols.

- Waiting for a 5, 15 or 60-minute bar to close under the stop differs from selling at the touch by less than 0.1% of
  the entry price, and the sign changes by year and symbol. In 2026 the 15-minute rule was slightly worse on all five
  (-0.03% to -0.10%).
- Only 7% to 12% of touches have no 15-minute close under the stop within 24 hours.
- Re-checking the price at execution (sell only if it is still under the stop) changes nothing (within 0.07%).
- A 3% stop is touched within 24 hours for 24% of BTC entries, 34% ETH, 48% SOL, 49% ARB and 55% TAO.

**After a sharp fall stops** (`results/post_flush.txt`, `results/v_rebound.txt`). From the first minute the live
brake no longer holds a stop-loss, the price is on average +0.05% to +0.07% higher one hour later; when the fall is
at least 2% off the 4-hour high, +0.08% to +0.12%, and higher in 53% to 56% of cases. That is about one trading
fee. A strong upward speed inside the five minutes after a sharp fall is followed by +0.07% to +0.13% at one hour.

**At the US cash open** (`results/us_open.txt`). A fall of at least 2% that ends inside the first 15 minutes after
09:30 New York is followed by +0.1% to +0.3% one hour later on all five symbols, against +0.08% to +0.12% at other
times; 100 to 460 cases per symbol, so the intervals are wide.

**The AI's real plans** (`results/real_plans.txt`, 20 Nov to 7 Dec 2026, a falling market). Of 89 filled BUY plans
with a stop and a target, the target came first 18 times and the stop 69 times. On those 69: selling at the touch
-2,004 USD, waiting for the 15-minute close -1,997 USD, holding 24 hours more -3,992 USD. Of the eleven stop-loss
sells since 4 Dec, eight came within four minutes of the 30-minute low; of the first ten, the price was lower four
hours later in eight and 24 hours later in seven, about 550 USD saved at 24 hours.

## What was done with it

The stop-loss stays: on the AI's real plans it halved the loss against holding a day longer. No exit-timing rule
earns money on this history, so the two rules the owner chose on 7 Dec 2026 are about behaviour, not expectation:

- `autonomous_trading_plan_invalidation_close_min = 15`: a filled plan turns `[INVALIDATED]` only when a 15-minute
  bar closes beyond its stop, as the playbook already said ("stop out on a close"). Neutral in money on this data;
  it removes the stop-outs on a wick (7% to 12% of touches).
- `autonomous_trading_stop_loss_us_open_grace_min = 15`: no by=AI stop-loss in the first 15 minutes after the US cash
  open, the one place where the bounce is consistent across symbols.

Not adopted: a pause after every sharp fall and a hold while the speed has turned up (about one fee), and a re-check
of the price at execution (no effect).
