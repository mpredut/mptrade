# STRATEGY — trading logic and decisions (reference notes)

A snapshot of the design intent (mid-2026). For exact thresholds and commits check the
current code — what lives here are the durable "whys", not the live state.

## Trend detection (`priceAnalysis.py` + `trend_survival.py`)
- **The +48h detection lag is INTENTIONAL.** The trend duration includes a lag of ~2 days:
  empirically, by the time the detector confirms a trend it had started ~2 days earlier. It is an
  explicit parameter, `detection_lag_hours` (default 48 in `getTrendLongTerm_fixed`, 0 in the pure
  `detect_long_term_trend`), capped at the data span. **Do NOT remove it in a refactor** (it was
  once "fixed" by mistake, before the intent had been explained).
- **The cash weight (`get_trade_weight`) is an empirical survival curve, not a fixed T=14 Gaussian.**
  - `trend_survival.py`: S(age) per coin; `estimate_T(symbol)` (T_emp = max(P90, 2·median),
    hybrid with a prior of 14, disk cache with a 7-day TTL). Live BTC/TAO -> T is about 8 days.
  - **`lindy_plateau=True`**: P(continues | age) is roughly flat (0.65-0.75) at every age, so
    past the peak the weight stays at the peak ("late in a trend, behave as if mid-trend" — empirically validated).
  - **The Mann-Kendall filter** (`mk_alpha=0.05`) discards ~30% of windows as noise; Hurst is informative.
  - **The market regime does NOT change the duration** — it is invariant across bull/bear/range
    (the median of ~3 days is identical); analysed and abandoned (per-regime turned out to be a
    small-sample artefact). A global T plus the plateau is enough.
  - **Chop regime fallback & proxy (`offline/research/CHOP_WEIGHT_BENCHMARK_2026-10-05.md`)**:
    When a symbol is in consolidation (Mann-Kendall $p > 0.05$), `PROXY_BTC` achieves the highest net
    return for altcoins (+0.54% on TAO vs +0.41% flat), while fixed chop weight 0.03 minimizes BTC
    drawdown. Enforced via unified `order_guard.resolve_trade_weight`.
  - Offline ML research models (`forecast.py`, PyTorch LSTM `priceprediction.py`, and Chronos foundation models) are isolated in `offline/research/ml_forecast/`. The operational trend survival and persistence logic is consolidated into `intelligence/internal/state/persistence.py`.

## Market Intelligence Execution Guards (`order_guard.py` + `intelligence/`)
A multi-pillar execution defense layer evaluated before sending BUY orders to exchanges:
- **Anti-FOMO Parabolic Surge Guard**: Detects vertical price spikes ($\ge 15.0\%$ in 2 hours, scaled by 1h volatility) and defers BUY orders until a healthy pullback occurs, preventing entries into blow-off tops.
- **Weibull Trend Exhaustion Guard**: Calculates survival hazard probability. When trend age exceeds empirical survival $P90$ (e.g. 7.0 days for BTC, 6.7 days for TAO), new BUY allocations are downscaled to 25% of standard sizing.
- **External Orderbook Wall & Whale Divergence Guard**: Microstructure vetoes that block BUY entries into massive institutional ask walls ($\ge \$1,000,000$) or during short-covering fakeouts where price rises without open interest expansion.
- **Liquidation Cascade Guard**: Prevents catching falling knives during sudden derivative liquidation waterfalls.
- **Macro Geopolitical & Gemini High-Stake Shield**: Evaluates real-time geopolitical crisis news and subjects high-notional orders ($\ge 1,000$ EUR) to Gemini LLM risk evaluation.

`monitortrades` plus `bapi_placeorder.if_place_safe_order`: the guard takes its reference from the
last `MT_GUARD_WINDOW_DAYS` (default **12**) days (`min(sell)` for a BUY, `max(buy)` for a SELL). It
used to be 14 — an old sell blocked re-entry after a crash (the TAO incident, June 2026); reduced to 12.

## Trailing -- crash breaker plus re-buy
Unified `trailing_stop.py` (`--venue all|binance|kraken|hyperliquid`, configured per venue in `*/trailing_stop.conf`):
- **Breaker:** sells the FREE balance if the price falls from its peak (BTC ~-22% / -20% / Kraken -15%),
  with `force=True`; it does NOT touch positions locked in TP orders. Recommended UNCONDITIONALLY on
  trend (so protection is never blocked by a misread trend).
- **Re-buy after a crash** (`TRAILING_REBUY_ENABLED`): after a crash stop it arms a re-buy in
  `statedb/bots/trailing_state_<venue>.json`; it buys back once the price recovers `TRAILING_REBUY_BOUNCE_PCT`%
  (~1.2) from the low, with `bypass_profit_guard`. It skips when the trend is CLEARLY down. There is a
  `min_profit_pct` before activation (so it does not sell at a loss on a normal dip).

## Centralized Position Exit Manager (`PositionExitManager`: MHDSL & MDHTP)
Consolidated in [`strategies/position_exit_manager.py`](file:///home/predut/mptrade/strategies/position_exit_manager.py), this engine provides a unified, provider-agnostic mirror state machine across Binance (`monitortrades.py`), Kraken/Hyperliquid (`strategies/spot_engine.py`), and Trading 212 (`t212/strategy.py`):
- **Take-Profit (MDHTP):**
  - **Priority 0 (Hard TP Spike):** Optional instant partial liquidation (e.g. +20% spike sells 50%).
  - **Priority 1 (Trend Riding Initiation):** When trend is UP, defers exit at `gain_threshold` and rides the rally, tracking peak price and peak gain.
  - **Priority 2 (Guaranteed Profit Floor):** Circuit breaker guaranteeing a minimum locked-in gain (e.g. $\max(\text{gain} \times 0.50, 0.8\%)$).
  - **Priority 3 (Dynamic Micro-Trailing):** Volatility-scaled pullback from peak ($k=1.5 \times \text{vol}_{1h}$, clamped $1.5\% - 6.0\%$).
  - **Priority 4 (Stagnation Timeout):** Exits after 18 minutes (1080s) of stagnant consolidation without a fresh high.
  - **Priority 5 (Trend Reversal):** Immediately liquidates to market when the trend flips down.
- **Stop-Loss (MHDSL):**
  - **Priority 1 (Hard Disaster Floor):** Volatility-scaled circuit breaker ($\max(\text{loss} \times 0.30, \text{vol}_{1h} \times 0.85, 0.8\%)$) that exits unconditionally with $0\text{ ms}$ delay, bypassing trend deferral.
  - **Priority 2 (Bounce Protection):** When trend is UP, defers stop-loss for up to 220s to allow technical mean-reversion. Tracks swing low and peak bounce. Triggers immediate exit on structural break (breaking prior low), bounce rollover (pullback exceeds ratcheted threshold), or 220s timeout.
  - **Priority 3 (Smart Stop-Loss Controller):** Interrogates microstructure orderbook absorption to prevent selling into temporary predatory wicks.
- **Symmetrical Re-Entry Mirror (MHDRE):**
  - **Post-STOP:** Tracks trough; requires confirmed bounce above trough; enforces ratchet against rollover and bear trend gate before allowing re-entry.
  - **Post-TP / Sale:** In bull trends, tracks peak and awaits healthy pullback; in sideways ranges, demands a discount drop below the last sale price.


## T212 (`t212/t212_bot.py` — one process, one thread per enabled section in `t212_bot.conf`)
- **Trades next to the AI executor** since 24 Dec 2026, in the regular US session only, on the same shares.
  `STRAT_MAX_BUDGET` caps the cost of the whole holding, the AI's and the owner's lots included.
  `T212_BOT_OBSERVE_ONLY = true` stops it: it cancels its resting orders and only follows the position.
- **Never sells at a loss** (`STRAT_STOP_LOSS_PCT = 0`): the take-profit and the trailing judge the whole holding by
  its average cost, then each SELL is cut to the lots it may close: every lot in profit, whoever bought it, and its
  own lots when those are in profit taken together (`_permitted_sell_qty`; "Who sells at a loss" in
  [GUARDS_AND_BRAKES_ARCHITECTURE.md](GUARDS_AND_BRAKES_ARCHITECTURE.md)). The accepted risk: capital locked up
  during a decline. After a sale in profit it buys again only lower, or on a pullback in an uptrend (the re-entry guard).
- **Its BUYs pass no news, macro or trend brake of the fleet**, only its own trend gate and the budget.
- **Scale-out TP ladder & Range Distribution** (`STRAT_TP_LADDER`, e.g. `11:33,20:33,30:34` or range format `5-25:5:bell`):
  Supports dynamic generation of ladders using linear, geometric, exponential, front-heavy, back-heavy, or normal bell-curve distributions (`5-25:5:bell` places 5 rungs between +5% and +25% concentrated around the center).
- **MHDSL & MDHTP Integration:** Configurable via `STRAT_SL_MHDSL_ENABLED=true` and `STRAT_TP_MDHTP_ENABLED=true`, enabling the full PositionExitManager state machine.
- **Exits:** MDHTP, trailing and stop-loss use MARKET; the single TP and the ladder, used with MDHTP off, stay LIMIT.
- **Generic config** (`MAX_BUDGET` plus `STRAT_ENTRY_PCT`/`STRAT_DCA_PCT`, `MAX_DCA_BUYS=auto`):
  change the budget and entry, DCA and the counter scale by themselves.
- **FX:** the T212 account has a RON base, so orders stay `currency=RON` and the FX
  `STRAT_FX_FEE_PCT` (0.15%) per direction applies. Converting the cash does NOT change the account
  base — only a NEW account with a USD base escapes the FX cost.
- **Lessons:** (1) on `selling-not-owned`, check the PENDING orders (a reservation), not just the
  state; (2) in the ladder, the last tranche = held minus the sum of the others AND it must leave
  ~$5-6 free (`STRAT_LADDER_MIN_FREE`), otherwise T212 rejects it (`min-opened-position`); the provider
  resends such a SELL once, leaving that much (RGNT takes 1 decimal, so selling all leaves a crumb);
  (3) alert ONCE per episode / high-water mark (stop-loss spam exhausted the free ntfy.sh quota -> 429).

## Kraken xStocks (SPCX and every other one held)
The owner buys xStocks by hand (the Kraken EU API refuses a BUY); the AI executor may only sell them.
`[KRAKEN_SPCX]` in `instruments.conf` carries the policy and, through `adopt.held_min_qty`, is the template
of every other xStock the account holds: `cacheManager` registers a new one from the balance
(`statedb/portfolio/adopted_instruments.conf`), the orchestrator restarts the fleet, and from then on it has a
price, a cost basis, a place in the NAV, AI sales and the hold bias of SPCX. The purchase is read from the last
`KRAKEN_CACHE_LOOKBACK_H` of the Kraken ledger; paid in USD or a dollar stablecoin it gives the cost. Shares
without a known cost (paid in EUR, transferred in, bought earlier) are never sold by the AI: only the owner
sells them. The hold-bias floor of an xStock is firm (`autonomous_trading_hold_bias_firm_symbols`): the AI sells it
at the raised gain or not at all, also in an explosive fall. A sold xStock stays registered; a section of its own
with `enabled = no` retires it. `kraken/kraken_xstock_watch.py` only watches IPO allocations and is stopped.
When to buy reaches the owner as a `MANUAL BUY <symbol>` email (`AutonomousIntentGateway.dispatch_manual_buy_alerts`,
every executor cycle): the price is one step under the last fill or, while it is over that fill, under the high since
it (1h bar archive), then again one step lower each time. The step is the venue profit margin under a SELL and 0.75 x
ADR7 (the hold-bias floor) under a BUY or a high. It is a price rule, not a forecast.
See also [ARCHITECTURE.md](ARCHITECTURE.md).
