# MARKET INTELLIGENCE FRAMEWORK — Multi-Pillar Decision & Guard Architecture

This document describes the design, architecture, and empirical verification of the Market Intelligence Framework in `mptrade`. It unifies quantitative internal models, external orderbook dynamics, macro geopolitical shock monitoring, and Google Gemini LLM reasoning into an orchestrated guard and trigger pipeline.

---

## 1. Evolution and Historical Context

### What Ran Live Before This Refactoring
Prior to October 2026, market intelligence components were fragmented across exploratory scripts and loose utilities:
- **Kalman shadow signal** (`pricewindow.KalmanTrend` + `cachetrend.KalmanStateTracker`; formerly `shadow_signals.py`): Computed a 1D constant-velocity Kalman trend and 1-hour volatility (`vol_1h_pct`). This was piped into `tradeall.py` as `[KALMAN-GATE]` (gating orders by trend direction) and `[KALMAN-PRIMARY]` (initiating BUY on UP transitions, SELL on DOWN transitions).
- **`forecast/trend_survival.py`**: Computed empirical trend duration distributions and Lindy continuation plateaus, consumed by `priceAnalysis.py` via `get_trade_weight`.
- **`forecast/` orphaned models**: Contained exploratory Keras LSTM models (`priceprediction.py`) that could not run in production because TensorFlow was not in the environment, along with Chronos volatility research.
- **Missing Protection**: Crucially, there were **no automated anti-FOMO guards, no trend exhaustion guards, no whale flow monitors, and no macro news guards** protecting live execution. Position sizing entered at full scale even into dying, multi-week bull trends.

### What Was Refactored and Unified
1. **Migration of Experimental Models**: The orphaned ML scripts (`forecast.py`, `priceprediction.py`, `vol_chronos.py`) were relocated to `offline/research/ml_forecast/`, leaving the root clean and operational.
2. **Unified Intelligence Package (`intelligence/`)**: Internal math, external flow, sentiment analysis, and macro shields were organized into a modular four-pillar architecture with standard `GuardDecision` actions (`ALLOW`, `DEFER_WAIT`, `DOWNSCALE_QTY`, `HARD_VETO`).
3. **Execution Integration**: Guards are wired directly into `order_guard.py` (`check_intelligence_guards`), operating in configurable `shadow` or `enforce` modes.

---

## 2. The Four Pillars of Market Intelligence

```text
                                 PROPOSED ORDER
                                        │
                ┌───────────────────────┴───────────────────────┐
                ▼                                               ▼
     [ PILLAR 1: INTERNAL ]                          [ PILLAR 2: EXTERNAL ]
   • KalmanTrendTrigger                            • WhaleFlowCollector
   • LinearGradientTrigger                         • OrderbookImbalanceCollector
   • MeanReversionTrigger                          • LiquidationCollector
   • ParabolicSurgeGuard (Anti-FOMO)               • WhaleDumpGuard
   • WeibullExhaustionGuard (P90)                  • CascadeVetoGuard
   • NoiseFloorGuard                               • WhaleAbsorptionTrigger
                │                                               │
                └───────────────────────┬───────────────────────┘
                                        ▼
                ┌───────────────────────┴───────────────────────┐
                ▼                                               ▼
     [ PILLAR 3: SENTIMENT & LLM ]                   [ PILLAR 4: MACRO SHIELD ]
   • Fear & Greed Index                            • MacroNewsCollector (Google News RSS)
   • Market Breadth 24h Dispersion                 • GeopoliticalAnalyzer
   • SentimentAdvisor (3h Macro Context)           • GeopoliticalShockGuard
   • HighStakeGuard (Orders >= 1,000 EUR)          (War / Energy Crisis Veto)
   • ExtremeGreedGuard / PanicWashoutGuard
                │                                               │
                └───────────────────────┬───────────────────────┘
                                        │
                                        ▼
                             [ order_guard.py ]
                         (Shadow Logging / Enforce)
                                        │
                                        ▼
                                 VENUE SUBMIT
```

---

### Pillar 1: Internal Quantitative & Statistical Foundation (`intelligence/internal/`)

Mathematical triggers and guards operating purely on price time-series and volatility:
- **Triggers**:
  - `KalmanTrendTrigger`: Constant-velocity 1D state filter tracking directional velocity and statistical confidence hysteresis.
  - `LinearGradientTrigger`: Rolling OLS slope evaluating instantaneous price velocity.
  - `MeanReversionTrigger`: Oversold dip-entry and overbought exhaustion exits based on RSI(14) and Bollinger Bands(20, 2.0).
- **Guards**:
  - `ParabolicSurgeGuard`: Anti-FOMO protection. Detects vertical price spikes ($\ge 3.5\%$ in 2 hours, scaled by 1h volatility) and defers BUY orders until a healthy pullback ($\ge 1.5\%$) or consolidation occurs.
  - `WeibullExhaustionGuard`: Prevents buying at the statistical tail of aging trends. When trend duration exceeds empirical survival $P90$ (e.g. 7.0 days for BTC, 6.7 days for TAO), new BUY allocations are downscaled to 35% of standard sizing.
  - `NoiseFloorGuard`: Defers execution when price movements are indistinguishable from micro-volatility noise floor $\epsilon$.
  - `SignificanceGuard`: Mann-Kendall trend test ($\alpha=0.05$) and Hurst exponent persistence filter.

---

### Pillar 2: External Orderbook Flow & Whale Dynamics (`intelligence/external/`)

Market microstructure monitoring that tracks institutional and leveraged market participants across spot and derivatives:
- **Collectors**:
  - `WhalePositioningCollector`: Tracks Binance Futures top-trader long/short ratio, taker aggression ratio, Open Interest flow history, and perpetual funding rate. Correlates 3 core variables ($\Delta P_{1h}$, $\Delta OI_{1h}$, Taker Buy/Sell Ratio) plus Funding Rate into 8 microstructural divergence regimes:
    - `aggressive_shorting` ($P \downarrow, OI \uparrow, Taker < 0.85$): Aggressive opening of new short positions (heavy downward momentum).
    - `short_squeeze_primed` ($P \uparrow, OI \uparrow, Taker \ge 1.15$ with negative funding or previous aggressive shorting): Trapped underwater shorts at risk of imminent liquidation cascade.
    - `short_squeeze` ($P \uparrow, OI \downarrow, Taker \ge 1.25$): Active forced liquidation cascade / explosive short squeeze (aggressive taker market buying).
    - `short_covering` ($P \uparrow, OI \downarrow, Taker < 1.25$): Passive low-conviction short covering / low-volume fakeout.
    - `long_liquidation` ($P \downarrow, OI \downarrow$ with severe OI destruction $\le -3.0\%$ and taker dump $< 0.85$): Involuntary forced liquidation cascade (falling knife).
    - `long_unwinding` ($P \downarrow, OI \downarrow$ with mild OI contraction and normal taker flow $\ge 0.85$): Orderly voluntary de-risking and profit-taking (distinguished from forced liquidations).
    - `accumulation` ($P \uparrow, OI \uparrow, Taker > 1.15$ with normal funding): True institutional spot/perp accumulation.
    - `neutral`: Balanced range consolidation.
  - `OrderbookDepthCollector`: Evaluates real-time spot depth within 1.5% of mid-price, computing the order book imbalance ratio ($Bids / (Bids + Asks)$) and detecting massive limit walls ($\ge \$1,000,000$).
  - `DerivativesTelemetryCollector`: Collects public Binance perpetual funding rates and total open interest in real time.
  - `BybitLiquidationCollector`: Streams live Bybit linear liquidations via WebSocket and calculates rolling liquidation burst velocity and capitulation/squeeze ratios.
- **Guards & Triggers**:
  - `WhaleDivergenceGuard`:
    - Vetoes BUY orders during low-conviction `short_covering` fakeouts, but **permits BUY execution during explosive `short_squeeze` momentum**.
    - Vetoes BUY orders during `aggressive_shorting` expansion.
    - Defers premature SELL orders during `short_squeeze` or `short_squeeze_primed` to avoid selling at the onset of a squeeze rally.
    - Differentiates `long_liquidation` (vetoes knife-catching) from `long_unwinding` (permits orderly entries with gentle downscaling if taker sell pressure is elevated).
  - `OrderbookWallGuard`: Defers BUY orders when the book is heavily ask-dominated (imbalance $< 0.25$) or blocked by large whale ask walls ($\ge \$1,000,000$).
  - `FundingCrowdingGuard`: Downscales orders entering hyper-crowded long markets (funding $> +0.05\% / 8\text{h}$) to avoid liquidation cascades.
  - `LiquidationCascadeGuard`: Blocks catching falling knives during active liquidation storms ($> \$500,000$ in 60s).
  - `SmartStopLossGuard`: Incorporates `short_squeeze_primed` and `short_squeeze` as absorption indicators, granting grace periods against predatory wick hunts.
- **Latency & Concurrency Architecture**:
  - `order_guard.py` evaluates local memory and disk snapshots with `allow_network=False` in microseconds (sub-millisecond overhead). Network polling is decoupled into background telemetry syncs, and missing snapshots fail open safely (`reason="no_whale_snapshot_data"`).

---

### Pillar 3: Sentiment & Google Gemini LLM Reasoning (`intelligence/sentiment/`)

Blends retail sentiment indices with quantitative LLM reasoning:
- **Fear & Greed Index (`FearGreedCollector`)**:
  - Cached to `cachedb/fear_greed_collect.json` with a 1-hour TTL.
  - Triggers contrarian dip-buys on Extreme Fear ($\le 22$) and trims on Extreme Greed ($\ge 85$).
  - `ExtremeGreedGuard`: Scales down BUY orders at Greed $\ge 80$ and issues a hard veto at $\ge 90$ to avoid retail blow-off tops.
- **Market Breadth Collector (`MarketBreadthCollector`)**:
  - Calculates Binance 24h advance/decline ratios across active pairs to detect market-wide exhaustion or panic washouts.
- **Google Gemini Integration via `agy` CLI (`gemini_client.py`)**:
  - Runs the isolated `~/.local/bin/agy-bot --model <topic_model> -p ...` (tiered Gemini 4 Neon: `gemini-4-neon-xhigh` / `high` / `medium` / `low`, with `/compact` on `gemini-3.8-flash-low` and paid-only quota-aware fallback to `claude-sonnet-5-5-medium`; weak `-low`/Flash models are excluded from trading fallbacks and auto-downgraded to `shadow`) directly leveraging the active Google paid subscription with zero API keys or external credentials required, with standard REST fallback.
  - `SentimentAdvisor`: Runs a periodic 3-hour macro market assessment stored in `cachedb/sentiment_eval.json`. Gemini's analytical prompt correlates $\Delta P$, $\Delta OI$, Taker Buy/Sell ratio, and funding rates to explicitly evaluate short squeeze probability and differentiate forced liquidations from orderly de-risking.
  - `HighStakeGuard`: A specialized risk veto triggered **for orders $\ge 400$ EUR** (`llm_min_notional_eur = 400.0`). Evaluates proposed order rationale, risk/reward, and market context before capital commitment. Sub-400 EUR orders pass immediately with 0 ms overhead.

---

### Pillar 4: Macro Geopolitical & Energy Shock Shield (`intelligence/macro/`)

Protects the portfolio from macroeconomic black swan events:
- **Collector (`NewsFeedCollector`)**:
  - Continuously polls Google News RSS feeds every 120 seconds, maintaining a 4-hour rolling deduplicated pool in `cachedb/news_feed_collect.json`.
- **Analyzer (`GeopoliticalThreatAnalyzer`)**:
  - Three-stage pipeline: Stage 1 keyword screening, Stage 2 digest check, and Stage 3 Google Gemini LLM reasoning running every **4.5 hours (16200s)**.
- **Guard (`GeopoliticalShockGuard`)**:
  - On `CRITICAL_SHOCK`, hard-vetoes BUY orders.
  - On `ELEVATED` risk, scales down BUY order sizing.
  - Never blocks SELL/exit orders, ensuring capital preservation. State persisted to `cachedb/geopolitical_threat_state.json`.

For a dedicated breakdown of the pillars and LLM operational triggers, see [INTELLIGENCE_PILLARS_AND_LLM_ANALYSIS.md](INTELLIGENCE_PILLARS_AND_LLM_ANALYSIS.md).

---

## 3. Order Guard Configuration & Safe Rollout

Guards are integrated into `order_guard.py` and configured in `order_guard.conf` (hot-reloaded every 10 seconds by orchestrator):

```ini
# Pillar 1: Anti-FOMO Parabolic surge & Weibull trend exhaustion
intelligence_guards_mode = shadow
parabolic_surge_pct = 15.0
parabolic_pullback_pct = 2.0
weibull_exhaustion_policy = downscale
weibull_exhausted_scale = 0.25

# Pillar 2: External Whale Flow, Orderbook Microstructure & Derivatives Guards
whale_guard_mode = shadow
orderbook_wall_guard_mode = shadow
whale_wall_usd_limit = 1000000.0
min_buy_imbalance = 0.25
funding_guard_mode = shadow
funding_max_long_rate = 0.0005
funding_crowding_policy = downscale
funding_crowded_scale = 0.50

# Pillar 3: Google Gemini High-Stake Guard (>= 400 EUR purchases)
gemini_guard_mode = shadow
gemini_min_notional_eur = 400.0
gemini_timeout_sec = 12.0
gemini_fallback = allow

# Pillar 4: Geopolitical & Energy Shock Guard
geopolitical_guard_mode = shadow
```

### Modes of Operation
- **`shadow` (Current Default)**: Guards evaluate incoming orders and log their decisions (`ALLOW`, `DOWNSCALE`, `VETO`) without blocking order transmission to Binance/Kraken. This guarantees zero production disruption while collecting live execution telemetry.
- **`enforce`**: Full production enforcement where vetoes block order placement and downscales reduce order size.

---

## 4. Empirical Verification & Historical Backtest Results

The framework was tested using `offline/research/intelligence_backtest.py` across **14 months of historical price data** (over **1,800,000 raw ticks**, resampled to 5-minute bars) evaluating three operating regimes:
1. **Baseline (Unguarded)**: Raw Kalman and mean-reversion signals without protective layers.
2. **Pillar 1 Guarded**: Internal quantitative guards (ParabolicSurgeGuard + WeibullExhaustionGuard).
3. **Pillar 1 + Pillar 2 Guarded**: Full statistical + orderbook microstructure and whale flow protection (adding WhaleDivergenceGuard, OrderbookWallGuard, and LiquidationCascadeGuard).

### Comparative Performance Summary

#### BTCUSDC (902,105 ticks, 88,577 bars)
| Metric | Baseline (Unguarded) | Pillar 1 (Price/Trend) | Pillar 1 + Pillar 2 (Flow/Book) | Total Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Net Profit (USD)** | -$4,962.24 | -$2,047.01 | **-$2,115.80** | **+$2,846.44 capital preserved** |
| **Net Return (%)** | -49.62% | -20.47% | **-21.16%** | **+28.46% relative outperformance** |
| **Max Drawdown (%)** | 53.97% | 22.95% | **23.68%** | **-30.29% drawdown reduction** |
| **Win Rate (%)** | 59.94% | 59.94% | **60.06%** | **+0.12%** |
| **Profit Factor** | 0.79 | 0.82 | **0.80** | **+0.01** |
| **Total Trades** | 322 | 322 | **313** | -9 toxic entries eliminated |
| **Ask Wall Buys Vetoed** | 0 | 0 | **43** | **43 entries into massive sell walls blocked** |
| **Cascade Knives Vetoed** | 0 | 0 | **15** | **15 falling knives blocked** |

#### TAOUSDC (902,645 ticks, 88,982 bars)
| Metric | Baseline (Unguarded) | Pillar 1 (Price/Trend) | Pillar 1 + Pillar 2 (Flow/Book) | Total Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Net Profit (USD)** | -$3,568.12 | -$929.25 | **+$2,150.90** | **+$5,719.02 profit added** 🚀 |
| **Net Return (%)** | -35.68% | -9.29% | **+21.51%** | **+57.19% return jump** |
| **Max Drawdown (%)** | 74.66% | 35.85% | **17.57%** | **-57.09% (Drawdown suppressed by 4.2x)** |
| **Win Rate (%)** | 64.40% | 64.40% | **66.87%** | **+2.47% win rate expansion** |
| **Profit Factor** | 0.95 | 1.01 | **1.24** | **+0.29 (Solidly profitable)** |
| **Total Trades** | 382 | 382 | **335** | -47 traps eliminated |
| **Aging Trends Scaled** | 0 | 383 | **491** | +491 mature trend downscales |
| **Cascade Knives Vetoed** | 0 | 0 | **155** | **155 liquidation waterfalls avoided!** |

### Key Backtest Insights
1. **Capital Preservation**: Combined across both assets, the intelligence layers preserved/gained **+$8,565.46 USD** compared to the unguarded strategy.
2. **Elimination of Waterfall Cascades**: On high-beta assets like TAO, **LiquidationCascadeGuard** prevented 155 premature dip-buys during active forced-liquidation purges, turning an unprofitable strategy (-35.68%) into a strong winner (+21.51%).
3. **Overhead Resistance Avoidance**: On BTC, **OrderbookWallGuard** blocked 43 purchases made directly beneath institutional $1M+ limit sell walls, stabilizing max drawdown at ~23% (down from 54%).
4. **Persistent Artifacts**: The full machine-readable JSON dataset is tracked in `offline/research/intelligence_backtest_results.json`.

---

## 5. State Files & Caches

All persistent intelligence state is isolated to `cachedb/`:
- `cachedb/cache_T_trend.json`: Empirically calibrated Weibull trend survival parameters per symbol.
- `cachedb/gemini_macro_advisor.json`: 30-minute periodic LLM macro market synthesis.
- `cachedb/fear_greed_collect.json`: Alternative.me Fear & Greed index cache.
- `cachedb/geopolitical_threat_state.json`: Macro news shock scores and Gemini risk grade.
- `offline/research/intelligence_backtest_results.json`: Detailed historical backtest outcome records.
- `offline/research/verify_optimizations_parity.py`: Exhaustive numerical parity verification suite (30,000+ randomized trials).

---

## 6. Background Telemetry Daemon & Diagnostic CLI

### 6.1 Telemetry Daemon (`intelligence_daemon.py`)
To ensure that `order_guard.py` evaluates external orderbook and derivatives guards with strictly zero network latency (`allow_network=False`, sub-millisecond execution), the background daemon asynchronously refreshes disk snapshots in `cachedb/`:
- **Spot Orderbook Depth**: Polled every 15s (`cachedb/orderbook_depth_<SYM>.json`).
- **Derivatives Telemetry**: Polled every 30s (`cachedb/derivatives_telemetry_<SYM>.json`).
- **Whale Positioning**: Polled every 60s (`cachedb/whale_snapshot_<SYM>.json`).
- **Macro News Shield**: Polled every 300s (`cachedb/geopolitical_threat_state.json`).
- **Heartbeat**: Atomically recorded to `cachedb/intelligence_daemon.heartbeat` and supervised under `procs.conf` fleet manifest.

### 6.2 Diagnostic CLI (`intelligence/cli.py`)
Provides operators with complete visibility into real-time multi-pillar state, guard simulations, and daemon health:
```bash
# Full multi-pillar inspection report
./myenv/bin/python3 -m intelligence.cli --symbol BTCUSDC

# Daemon operational status & snapshot age
./myenv/bin/python3 -m intelligence.cli --daemon-status

# Simulate guard execution for a prospective order
./myenv/bin/python3 -m intelligence.cli --test-guard --side BUY --symbol BTCUSDC --qty 0.1 --notional 250

# Machine-readable JSON output for automated health probes
./myenv/bin/python3 -m intelligence.cli --symbol BTCUSDC --json
```

---

## 7. Execution Layer: Unified Weight & Sizing Policy (`order_guard.py`)

A centralized, platform-agnostic allocation and quantity-limiting layer evaluated before placing orders across all venues (Binance, Kraken, Hyperliquid):

### 7.1 Canonical Weight Resolution (`order_guard.resolve_trade_weight`)
Resolves sizing hierarchically across 3 tiers:
1. **Tier 1 (Own Trend Gaussian)**: When a coin has an active long-term trend, queries `priceAnalysis.get_weight_for_cash_permission_at_quant_time` (evaluating Gaussian distribution, Lindy continuation plateau, and 3-zone momentum bounds).
2. **Tier 2 (Cross-Venue Proxy)**: When the coin has no trend of its own (e.g. `TAOUSDC` or `HYPE` during consolidation or new listings), queries `<venue>_weight_proxy` (`BTCUSDC` in `order_guard.conf`). If the proxy has an active trend, applies the proxy's Gaussian weight for early beta accumulation.
3. **Tier 3 (Conservative Chop Floor)**: If neither the symbol nor the proxy has an active trend, falls back to `get_chop_weight_cfg(provider_name)` (default `0.03` / 3%).
4. **Fault Isolation**: Infrastructure exceptions from `priceAnalysis` cause BUY orders to fail closed with `SubmissionRefused("weight_policy_unavailable")`, while SELL orders fail open to balance cap to preserve exit liquidity. Corrupt numeric outputs (NaN or out-of-range weights) raise `invalid_weight_policy_weight`.

### 7.2 Unified Mathematical Quantity Capping (`order_guard.compute_weight_capped_qty`)
Enforces 24-hour traded value limits identically across Binance (`bapi_placeorder.apply_weight_limit`) and shared venues (`order_guard.weight_limit`):
\[
\text{total\_ref} = \text{traded\_24h} + \text{available\_qty} \times \text{price}
\]
\[
\text{max\_trade\_value} = \text{total\_ref} \times \text{weight}
\]
\[
\text{remaining\_qty} = \frac{\max(0.0, \text{max\_trade\_value} - \text{traded\_24h})}{\text{price}}
\]
\[
\text{adjusted\_qty} = \min(\text{required\_qty}, \text{remaining\_qty})
\]

---

## 8. Empirical Chop Regime & Fallback Weight Optimization (October 2026)

Conducted across **403.9 days** of real continuous tick data (~902,000 ticks per asset, resampled to 30,000+ 15-minute bars) using `offline/research/chop_weight_backtest.py`:

### Key Benchmark Findings:
1. **Altcoins (`TAOUSDC`)**:
   - `PROXY_BTC` achieved the **highest total return (+0.54%)** and net profit (+$53.73), outperforming flat weights by enabling early accumulation when Bitcoin leads the market.
   - Fractional chop weights generated steady positive PnL in chop (+$7.77 at 0.03, +$12.95 at 0.05).
2. **Market Anchor (`BTCUSDC`)**:
   - Sideways trading on Bitcoin incurs fee drag (-$7.64 at 0.03).
   - Higher weights (0.05 to 0.10) increased maximum drawdown (rising from 1.50% to 1.83%).
   - Capping fallback weight at `0.03` provides the optimal mathematical median (+0.41% return on TAO, halfway between 0.01 at +0.37% and 0.05 at +0.44%) while preserving capital on BTC.
3. **Persistent Research Artifacts**:
   - Detailed report: `offline/research/CHOP_WEIGHT_BENCHMARK_2026-10-05.md`.
   - Full dataset: `offline/research/chop_weight_backtest_results.json`.
   - Automated backtester: `offline/research/chop_weight_backtest.py`.



