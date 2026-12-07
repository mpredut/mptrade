# Reference window of the BUY profit gate (research only)

The profit gate lets a BUY through when it sits at least the venue margin (1.15%) under the lowest open sale
inside a reference window. In the flat regime, which the price trend reads almost always, that window was 24 hours.
A bot that sold is therefore locked out for a day and then free to buy at any price. On 7 Dec 2026 tradeall bought
2,307 USD of ARB at 0.1090 one minute after its last sale (0.0996) left the window.

Question: do the buys made right after the lock ends pay, and would a longer window have been better?

Nothing here is imported by the fleet. Both scripts are read-only over a workspace and place no orders.

## Scripts

- `fills_replay.py` - every real BUY fill in front of the real reference function of the gate
  (`order_guard._resolve_window_ref_from_orders`, strict active-cycle) with windows of 24, 48 and 72 hours; result
  of each lot from the sells that closed it plus its remainder at a horizon; and a counterfactual that walks the
  fills in order and drops the buys a longer window refuses. Seconds to run.
- `tradeall_gate_replay.py` - the trend bot's Kalman replay (`offline/backtests/tradeall.py`) on the dense price
  archive with the gate in front of its simulated broker, per window and with two exit models. It answers what
  `fills_replay.py` cannot: what the bot buys instead. About ten minutes per run on 145 days of BTC ticks.

Run them on DEV from the repository root (data: the DEV copy of the PROD `cachedb`):

    python -m offline.research.profit_window.fills_replay --root ~/mptrade
    python -m offline.research.profit_window.tradeall_gate_replay --symbol BTCUSDC --start 2026-07-15 \
        --ticks ~/mptrade/cachedb/prices/cache_365_price_BTCUSDC.jsonl --windows 0,24,48,72 --exits profit,trend

## What the real fills say (`results/fills_replay_2026-12-07.txt`)

821 BUY fills of 20 USD or more, 481k USD: BTCUSDC and TAOUSDC from Aug 2025, ARBUSDC from Sep 2026, HYPEUSDC from
Nov 2026. Lot result 72 hours after the buy, fees not included:

| Buy | Lots | Cost USD | Result at 72h | Winners |
|---|---|---|---|---|
| clear of every open sale of the last 72h | 475 | 253,316 | +1,336 (+0.58%) | 61% |
| late, 24-48h after a sale | 61 | 47,026 | -929 (-2.15%) | 39% |
| late, 48-72h after a sale | 36 | 17,649 | +303 (+1.81%) | 71% |
| above the 24h reference (lanes the gate does not bind) | 249 | 163,181 | -1,205 (-0.85%) | 49% |

Walked in order, a 48h window drops 65 buys worth 55,496 USD that lost 1,050 USD to date (975 USD at 72h marks).
A 72h window drops 96 buys that lost 721 USD: the extra ones, 48 to 72 hours after a sale, made money. In the
last 60 days the 48h window drops 39 buys worth 36,761 USD that lost 455 USD. By symbol the loss sits in BTC
(14 lots, none a winner at 72h) and TAO (39 lots); the four HYPE lots won.

## What the trend-bot replay says (`results/tradeall_gate_replay_2026-12-07.txt`)

Kalman replay on the dense archive (BTC and TAO 145 days, ARB 51, HYPE 33; buy and hold -22% to -44%), net USD
per symbol on a notional of 1,000 USD per trade, fee 0.1% per leg, summed over the four symbols:

| Exits | No BUY gate | 24h | 48h | 72h |
|---|---|---|---|---|
| SELL only in profit (the live SELL reference) | -1,149 | -1,054 | -658 | -737 |
| SELL on every Kalman DOWN | -11,731 | -1,492 | -930 | -857 |

48h beats 24h in seven of the eight symbol and exit pairs (BTC with profit-only exits is 15 USD worse) and
72h does not clearly beat 48h: better with trend exits, worse with profit-only exits, where TAO loses
131 USD more. Every variant loses in this market; the gate is what keeps the Kalman signal from churning
(1,413 BTC buys without it, 118 with the 48h window).

## Limits

- Owner tags in the fill history are partial, so manual buys cannot be separated from old bot buys; the gate
  binds only bots and the AI's guarded lane.
- The period is a falling market (BTC -27%, ARB -44% over the dense archive), where any re-entry after a
  bounce tends to lose. It says nothing about a sustained rise.
- `fills_replay.py` removes buys; it does not add the ones a patient bot would have made later.
- `tradeall_gate_replay.py` trades one fixed notional, long or flat, on the Kalman signal alone. Live tradeall has
  weights, daily caps and the flow and order-book guards in front of it and trades far less often.

## Decision

`dynamic_window_flat_h` went from 24 to 48 in `order_guard.conf` on 7 Dec 2026 (owner decision). Only BUY reads
that window; every SELL reference is hybrid, last or strict. Both replays point the same way: 48h over 24h, and
no case for 72h.

The reference of a window is the lowest sale not yet bought back, not the lowest sale, so a wider window can be
the more permissive one: on 7 Dec at 15:07, with a bear read selecting 72h, a BTC BUY passed at 50,582 under
72h and at 41,755 under 48h, and an ARB BUY at 0.1177 against 0.0940. It was rare on the real fills (2 of 822
buys were refused by 48h and passed by 72h). Since that evening the dynamic windows are nested in
`order_guard._nested_dynamic_window_ref`: a regime's reference is the strictest of its own window and of the
shorter ones. Both scripts here still judge each window alone.
