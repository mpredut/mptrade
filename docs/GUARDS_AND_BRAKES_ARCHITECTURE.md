# MPTrade Fortress Architecture: Pillars, Guards, Brakes & Triggers

**Status:** Production Reference  
**Last Updated:** October 2026  
**Audience:** Core Developers, Quant Officers, System Architects  

---

## 1. Top-Level Entry Point & Architectural Choke Point

[`order_guard.py`](file:///home/predut/mptrade/order_guard.py) is the **single top-level root entry point** for all trading engines (`tradeall`, `rtrade`, `monitortrades`, `kraken`, `hyperliquid`). No order can reach an exchange without traversing this choke point.

`order_guard.py` coordinates the **Symmetrical 6-Category Guard Hierarchy** ([`guard_hierarchy.py`](file:///home/predut/mptrade/guard_hierarchy.py)) in a strict sequential pipeline, maintaining clean separation of concerns and deterministic fail-closed protection:

```mermaid
flowchart TD
    Order["🎯 NEW ORDER INTENT (BUY / SELL)\nChoke Point: order_guard.py"] --> GO["🛡 GO1 & GT_S / GT_M / GT_L\nOperational Daily Limit & Multi-Horizon Trend\n⚡ 0 ms | 🚫 NO LLM"]
    
    GO -- Passed --> GPROF["🛡 G_PROF: order_guard.profit_guard\nMathematical Profit Margin Reference\n⚡ 0 ms | 🚫 NO LLM"]
    GPROF -- Margin Violated --> VetoProf["⛔ VETO_STOP (Below Anchor / Basis)"]
    GPROF -- Passed --> P1["🛡 G_QLIMIT1 & G_QLIMIT2: qlimit_order_guard.py\nGaussian 24h Weight + Parabolic Surge + Weibull Exhaustion\n⚡ 0 ms | 🚫 NO LLM"]
    
    P1 -- Parabolic Spike / Dump --> VetoP1["⛔ VETO_STOP / DEFER_WAIT"]
    P1 -- Passed / Scaled --> P2["🛡 GI_OBOOK, GI_WHALE, GI_FUNDING: external_order_guard.py\nMicrostructure: Orderbook, Whales, Funding\n⚡ 0 ms local cache | 🚫 NO LLM"]
    
    P2 -- Massive Wall / Cascade --> DeferP2["⏳ DEFER_WAIT (Defer in worker retry buffer)"]
    P2 -- Crowded Perp Funding --> ScaleP2["📉 DOWNSCALE_QTY (Scale: 50%)"]
    P2 -- Passed / Scaled --> P3["🛡 GLLM1, GLLM2, GLLM3: llm_order_guard.py\nAI & LLM Layer: High-Stake, Sentiment 3h, Geopolitical 4.5h"]
    
    P3 -- War / Energy Critical Shock (GLLM3) --> VetoGeo["⛔ VETO_STOP (GLLM3 · GEO-SHIELD)"]
    P3 -- Elevated Geopolitical Risk (GLLM3) --> ScaleGeo["📉 DOWNSCALE_QTY (GLLM3 · GEO-SHIELD: 25-50%)"]
    P3 -- Large BUY (≥ $1500) Vetoed (GLLM1) --> VetoStake["⛔ VETO_STOP (GLLM1 · HIGH-STAKE)"]
    P3 -- Large BUY (≥ $1500) Scaled (GLLM1) --> ScaleStake["📉 DOWNSCALE_QTY (GLLM1 · HIGH-STAKE)"]
    P3 -- Passed / Approved --> Exec["🚀 EXCHANGE DISPATCH\n(Executed with Final Safe Quantity)"]
```

---

## 2. Guard Category & LLM Classification Matrix

To ensure absolute transparency between microsecond execution and qualitative reasoning, every guard has a single canonical code in [`guard_hierarchy.py`](file:///home/predut/mptrade/guard_hierarchy.py) and a dedicated coordinator module:

| Category & Guard Code | Coordinator Module | LLM Status | Execution Latency | Frequency / Cadence |
| :--- | :--- | :--- | :--- | :--- |
| **`GO1`, `GT_S`, `GT_M`, `GT_L`** | [`order_guard.py`](file:///home/predut/mptrade/order_guard.py) / [`market_regime.py`](file:///home/predut/mptrade/market_regime.py) | 🚫 **NO LLM** (Pure Math) | $0\text{ ms}$ (In-memory) | Every single order intent |
| **`G_PROF`** | [`order_guard.py`](file:///home/predut/mptrade/order_guard.py) | 🚫 **NO LLM** (Pure Math) | $0\text{ ms}$ (In-memory) | Every single order intent |
| **`G_QLIMIT1`, `G_QLIMIT2`** | [`qlimit_order_guard.py`](file:///home/predut/mptrade/qlimit_order_guard.py) | 🚫 **NO LLM** (Gaussian + Weibull) | $0\text{ ms}$ (In-memory) | Every single order intent |
| **`GI_OBOOK`, `GI_WHALE`, `GI_FUNDING`** | [`external_order_guard.py`](file:///home/predut/mptrade/external_order_guard.py) | 🚫 **NO LLM** (Pure Microstructure) | $0\text{ ms}$ (Local cache) | Every BUY & large SELL ($\ge \$700$) |
| **`GLLM3`** (`llm_geopolitical`) | [`llm_order_guard.py`](file:///home/predut/mptrade/llm_order_guard.py)<br>↳ [`geopolitical_guard.py`](file:///home/predut/mptrade/intelligence/macro/geopolitical_guard.py) | 🤖 **BACKGROUND LLM** | $< 1\text{ ms}$ at pre-trade | Asynchronous cycle: **Every 4.5 hours** |
| **`GLLM2`** (`llm_sentiment`) | [`llm_order_guard.py`](file:///home/predut/mptrade/llm_order_guard.py)<br>↳ [`sentiment_advisor.py`](file:///home/predut/mptrade/intelligence/sentiment/sentiment_advisor.py) | 🤖 **BACKGROUND LLM** | $0\text{ ms}$ at pre-trade | Asynchronous cycle: **Every 3.0 hours** |
| **`GLLM1`** (`llm_high_stake`) | [`llm_order_guard.py`](file:///home/predut/mptrade/llm_order_guard.py)<br>↳ [`high_stake_guard.py`](file:///home/predut/mptrade/intelligence/sentiment/guards/high_stake_guard.py) | 🤖 **ACTIVE LLM** | $\sim 10\text{--}15\text{ s}$ | Event-driven: **BUY $\ge 1500\text{ USD}$** (SELL unvetted) |

---

## 3. Category-by-Category Detailed Architecture

### Category `G_PROF` & `G_QLIMIT`: Profit Margin & Quantitative Limits (Internal)
* **Files:** [`order_guard.py`](file:///home/predut/mptrade/order_guard.py), [`qlimit_order_guard.py`](file:///home/predut/mptrade/qlimit_order_guard.py)
* **Role:** Internal mathematical invariants, capital preservation, quantitative sizing limits.
* **LLM:** 🚫 **NO LLM** — Deterministic math, $0\text{ ms}$.
* **Guards & Triggers:**
  1. `GO1` (`daily_limit_guard`): Rolling 24h trade count limit per symbol.
  2. `G_PROF` (`order_guard.profit_guard`): Mathematical profit reference floor against historical buys (for SELL) and the sales not yet bought back (for BUY). Which fills are still open is one account for every mode and both sides, the lot book (`open_lots`; `active_cycle_window_ref` reads it since 14 Dec 2026, when the BUY side stopped closing the most recent sale whatever its price); a window whose sales are all bought back counts every one of them again. In `dynamic` mode an order of a known quantity is paired with the open lots it would close, the dearest sales first for a `BUY`, and answers to the last one it reaches (`_aggregate_reference_prices`); with no quantity it answers to the strict extreme. In `lots` mode a `SELL` answers to the open buys it would close and is cut to those it is in profit against (`lot_book`, `lot_reference`; see "Who sells at a loss" below). The fills of isolated owners (`ISOLATED_FILL_OWNERS` in `providers/order_id_context.py`: `rtrade`) are no reference for the other callers, here and in the AI's per-symbol risk budget, lot book and flip cooldown (`is_isolated_owner_row`); such an owner still counts every fill in its own reference.
  3. `G_QLIMIT1` (`check_qlimit1_weight_limit`): 24h Gaussian persistence curve ($w(t) = \exp(-\frac{(t-\mu)^2}{2\sigma^2})$ over $0 \dots 1.4 \times T$) scaling allowed daily order volume. BUYs of self-capped bots (`QUANTITY_POLICY_EXEMPT_BUY_BOTS` in `providers/order_id_context.py`: `assetguardian` tiers, `vexecutor` deep bids, the one `rtrade` lot) may skip it; every other BUY keeps it.
     - Per-symbol exposure cap (`order_guard.symbol_cap_qty`, applied in `Instrument._apply_symbol_cap` right after the quantity decision; owner decision of 15 Dec 2026): a bot `BUY` is cut so that the cost of the symbol's open lots (the SELL lot book) plus the order stays within `symbol_cap_nav_pct` of unified NAV, and refused (`symbol_cap`, a queued deferral) when nothing tradable is left. The refusal records what it waits for (`retry_unlock`: the held base quantity and the NAV at which the open lots plus the minimum tradable notional fit, `order_guard.symbol_cap_nav_needed`, or `cap_zero` when `cap_pct == 0`), and the outbox worker (skipping before claim with zero disk writes, stat `skipped_cap`) and `assetguardian` (before preemption) skip blind re-placements until a fill changed the holding or the NAV rises past that level (`order_retry.cap_still_binds`). `symbol_cap_exempt_modules` (`ai_executor`, `rtrade`, `vexecutor`) buy outside it; resting bids are not counted. Evidence: `offline/research/tradeall_entries/`.
     - Profit-reference waiting line: a math-reference refusal reports the price the reference would pass at (`order_guard.profit_gate_pass_price`, `pass_price` in the outcome context). `assetguardian` checks it per symbol and side before preempting lower-priority open orders, against the effective submit price (`resolve_near_market_execution_price` + venue tick rounding), and clears the wait immediately when the effective submit price crosses it (`order_guard.profit_gate_holds`), when a fill changes the held base quantity, or after `RETRY_INTERVAL_SEC`. Queued profit-guard refusals keep their retry cadence: the reference moves with every fill and, for a BUY, the BREAKEVEN/SALVAGE stages lower the margin, so a later retry can pass at the same price.
  4. `G_QLIMIT2` (`check_qlimit2_order_guards`):
     - `ParabolicSurgeGuard`: Anti-FOMO 2h vertical surge/dump detector.
     - `WeibullExhaustionGuard`: Asymmetric Weibull survival & hazard rate ($S(t) = \exp(-(t/\lambda)^k)$) calibrated from `median_days` and `p90_days`, active strictly beyond the Gaussian persistence horizon ($t > 1.4 \times T$) so `G_QLIMIT1` and `G_QLIMIT2` never double-penalize the same trend age.

---

### Category `GI`: Market Microstructure & Flow (External)
* **File:** [`external_order_guard.py`](file:///home/predut/mptrade/external_order_guard.py)
* **Role:** Spot orderbook depth (`GI_OBOOK`), whale flow & OI divergence (`GI_WHALE`), perpetual derivatives crowding (`GI_FUNDING`).
* **LLM:** 🚫 **NO LLM** — Pure quantitative market microstructure, $0\text{ ms}$ local telemetry cache.
* **Guards & Triggers:**
  1. `OrderbookWallGuard` (`GI_OBOOK`):
     - *Telemetry:* `cachedb/orderbook_depth_collect.json`
     - *Trigger 1:* `min_buy_imbalance < 0.25` (less than 25% bids in top 20 book levels).
     - *Trigger 2:* Whale wall on the opposing side at or above `whale_wall_usd_limit` (default: $\$1,000,000$) that also dominates the opposing wall of the same snapshot above `max_sell_imbalance` ($0.75$, the shared 3:1 wall-dominance bound): a supporting bid wall defers a SELL when `bid_wall / (bid_wall + ask_wall) > 0.75`; an overhead ask wall defers a BUY when `ask_wall / (bid_wall + ask_wall) > 0.75`. The dominance test is scale-free, so venue-aggregated price buckets (Hyperliquid `nSigFigs` zones) never veto on size alone. On fine single-tick books (`ask_wall_bucket_step == 0`: Binance/Kraken and Hyperliquid top-of-book) the BUY ask-wall veto stays size-only, so a large resting order directly overhead still blocks an immediate buy.
     - *OI-unwinding release (SELL):* both bid-support vetoes (bid-heavy book `orderbook_heavily_bid_supported` and dominant bid wall `whale_buy_wall_supporting`) are released while $\Delta OI_{1h} \le$ `whale_accumulation_min_oi_1h_pct` ($-1.5\%/1h$). In a long-liquidation cascade those bids are pulled/eaten, so they are cascade fuel, not support (symmetric with `GI_WHALE`). The OI context is enriched into `OrderbookSnapshot.oi_1h_chg_pct` from the whale snapshot at guard-eval time (local cache, SELL only); no OI context keeps the veto (fail-closed). BUY side is unchanged.
     - *Brake:* `DEFER_WAIT` (holds order in worker retry queue until wall softens or pulls) or `VETO_STOP`.
  2. `FundingCrowdingGuard` (`GI_FUNDING` / `GI_CROWD`):
     - *Telemetry:* `cachedb/funding_rates_collect.json`
     - *Trigger:* Perpetual funding rate exceeds `funding_max_long_rate = 0.0005` (0.05% per 8h), signaling overcrowded long positioning prone to long squeezes.
     - *Brake:* `DOWNSCALE_QTY` (scales down size by `funding_crowded_scale = 0.50`) or `VETO_STOP`.
  3. `WhaleDivergenceGuard` (`GI_WHALE`):
     - *Telemetry:* `cachedb/whale_snapshot_<SYM>.json` (correlating $\Delta P_{1h}$, $\Delta OI_{1h}$, Taker Buy/Sell ratio, and perpetual funding rate).
     - *Trigger 1 (OI Divergence & Regime Matrix):* Classifies 8 distinct microstructural regimes:
       - `aggressive_shorting`: Heavy short expansion ($P \downarrow, OI \uparrow, \text{Taker} < 0.85$). *Brake:* `DEFER_WAIT` on BUY.
       - `short_squeeze_primed`: Shorts trapped underwater ($P \uparrow, OI \uparrow$ with negative funding or crowded shorts). *Brake:* `DEFER_WAIT` on SELL (allows rally to mature); permits BUY.
       - `short_squeeze`: Active forced liquidation cascade ($P \uparrow, OI \downarrow, \text{Taker} \ge 1.25$). *Brake:* Permits BUY momentum; `DEFER_WAIT` on SELL.
       - *SELL veto release (squeeze / accumulation):* the SELL deferral holds only while the buying impulse is alive, i.e. the freshest taker ratio (5m, else 15m) is above $\max(1.0, \text{Taker}_{1h})$; once the impulse fades below its own 1h baseline the SELL is released. The `accumulation` branch (whales $\ge 70\%$ long) additionally requires OI **not** unwinding ($\Delta OI_{1h} >$ `whale_accumulation_min_oi_1h_pct`, $-1.5\%/1h$): crowded longs are genuine accumulation only while OI is rising/stable; falling OI means those longs are closing/being liquidated (long-liquidation fuel), so the veto releases. The `short_squeeze` branch (shorts covering) is left untouched.
       - `short_covering`: Passive low-volume fakeout ($P \uparrow, OI \downarrow, \text{Taker} < 1.25$). *Brake:* `DEFER_WAIT` on BUY (`short_covering_fakeout`).
       - `long_liquidation`: Involuntary forced liquidation cascade ($\Delta OI \le -3.0\%$, taker dump $< 0.85$). *Brake:* `DEFER_WAIT` on BUY (`liquidation_cascade_active`).
       - `long_unwinding`: Orderly voluntary position closing (gentle OI drop, healthy taker ratio). *Brake:* Permits BUY with progressive downscaling (`DOWNSCALE_QTY`) only if taker selling is noticeable.
     - *Trigger 2 (Whale Taker Flow Supremacy):* Evaluates aggressive market taker sells against depth (`min_taker_ratio = 0.75`). If taker sell volume ratio breaches `taker_downscale_threshold = 0.90`, it triggers progressive size downscaling (`taker_downscaled_scale = 0.50`, `DOWNSCALE_QTY`) or absolute `VETO_STOP` before entering falling knives.
  4. `SmartStopLossGuard` (`[P2 · SMART-SL]`):
     - *Anti-Wick Hunt & Squeeze Protection:* Recognizes `short_squeeze_primed` and `short_squeeze` alongside whale long positioning ($\ge 60\%$) and book absorption, granting a 120s grace period instead of prematurely selling out of predatory wick hunts.

* **Design rationale -- positioning is context-dependent, de-weighted not eliminated (2026-12-05 BTC cascade):** `whale_long_pct` and bid walls are **not uniformly bullish**. The same crowded-long read that protected the HYPE dip (3 Dec: whales accumulating with OI rising -> correctly deferred panic sells at the bottom) became **false support** at the BTC cascade top (5 Dec: whales $67.5\%$ long + $\$3.9M$ bid wall @ 41585 while $\Delta OI_{1h} = -3.4\%$, regime `long_liquidation` -> those longs were liquidation fuel, the bids were pulled/eaten). The guards therefore **de-weight** the standalone positioning read by requiring OI confirmation (rising/stable OI = genuine accumulation -> keep the veto; unwinding OI = cascade fuel -> release), rather than eliminating the signal, which would discard the bottom protection. Open interest is the discriminator: rising OI = new money entering, falling OI = positions closing/being liquidated.

* **Design rationale -- BUY ask-wall veto made scale-free on aggregated books (2026-12-11 Hyperliquid HYPE):** `assetguardian` could not buy HYPE on Hyperliquid for 12h+ (1742 `whale_sell_wall_blocking` blocks vs 19 GT_S blocks on 2026-12-11). The "wall" was **not a single whale**: Hyperliquid's public L2 book is anonymous and the collector extends it with aggregated `nSigFigs=3/4` buckets (0.1\$ zones) to reach the $\pm1.5\%$ band. The live bucket flagged as a $\$1.9M$ ask wall held **~200 separate orders** (avg ~\$9.5k); the largest bid wall was even bigger (\$2.8M, 223 orders), so `ask_wall_imbalance = 0.44`. The SELL side had already been made scale-free (2026-12-05) for exactly this bucket inflation, but the BUY side stayed size-only, so it compared a multi-order bucket sum against a single-order $\$1M$ threshold and vetoed essentially every BUY whenever normal ask depth existed. The fix mirrors the SELL dominance test on the BUY side **only for aggregated buckets** (`ask_wall_bucket_step > 0`): the ask wall must dominate the bid wall of the same snapshot (`ask/(bid+ask) > max_sell_imbalance`). Smooth normal depth inflates both sides alike and passes; a genuine whale wall -- **even one hidden across many small orders stacked at one price** (owner caveat: whales split to manipulate) -- inflates its own bucket over the opposing one and still vetoes. Fine single-tick books keep the size-only BUY protection unchanged. No new config key or snapshot field: reuses `ask_wall_bucket_step`, `largest_bid_wall_usd`, `largest_ask_wall_usd`, `max_sell_imbalance`.
* **Leading-indicator retention & exposure:** the reliable pre-drop warnings — spot CVD, OI direction, realized liquidations, sentiment/macro — are retained for **24h** in `microstructure_cycle_history.json` (per-cycle OI/CVD/whale/taker/funding/orderbook **and** `realized_liq_15m_long_usd`/`short_usd`/`events`; retention derived from the executor cadence anchor, `microstructure_history_retention_mult = 240`). The composite regime already computed by `microstructure_evaluator` (`RETAIL_PERP_LONG_TRAP`, `INSTITUTIONAL_SPOT_ABSORPTION_SQUEEZE`, `long_liquidation`, `short_squeeze`) is exposed to the AI as a factual `flow_regime` tag (`liq_cascade`/`long_trap`/`spot_squeeze`/`short_squeeze`), rendered only when significant so the empty-sensors prompt budget is unchanged. This is a factual market state, not a guard directive — the AI still owns the judgment.

---

### Category `GLLM`: AI Intelligence Layer (`GLLM1` High-Stake, `GLLM2` Sentiment Advisor, `GLLM3` Geopolitical Shield)
* **Files:** [`llm_order_guard.py`](file:///home/predut/mptrade/llm_order_guard.py), [`intelligence/sentiment/guards/high_stake_guard.py`](file:///home/predut/mptrade/intelligence/sentiment/guards/high_stake_guard.py), [`intelligence/sentiment/sentiment_advisor.py`](file:///home/predut/mptrade/intelligence/sentiment/sentiment_advisor.py), [`intelligence/macro/geopolitical_guard.py`](file:///home/predut/mptrade/intelligence/macro/geopolitical_guard.py), [`intelligence/macro_analyzer.py`](file:///home/predut/mptrade/intelligence/macro_analyzer.py)
* **Role:** Qualitative AI reasoning, macro shock detection, and real-time high-notional risk vetting.
* **LLM:** 🤖 **ACTIVE & ASYNC LLM** (Google Gemini via isolated `agy` CLI).
* **Guards & Sub-Components:**
  1. `GeopoliticalThreatShield` (`[P3A · GEO-SHIELD]`):
     - *Async Background Cycle:* Evaluated every 4.5 hours (`macro_llm_interval_h = 4.5`) via LLM reasoning on international news feeds (`cachedb/news_feed_collect.json`).
     - *Output File:* `cachedb/geopolitical_eval.json`.
     - *Pre-Trade Check:* $< 1\text{ ms}$ local disk cache read on every BUY order.
     - *Threat Levels:*
       - `NORMAL` ($\text{risk} < 0.35$): `ALLOW`.
       - `ELEVATED` ($0.35 \le \text{risk} < 0.70$): `DOWNSCALE_QTY` (scale to 50%).
       - `HIGH` ($0.70 \le \text{risk} < 0.85$): `DOWNSCALE_QTY` (scale to 25%).
       - `CRITICAL_SHOCK` ($\text{risk} \ge 0.85$, kinetic war escalation, oil embargo, systemic banking freeze): `VETO_STOP` (hard block on all new long entries).
  2. `SentimentAdvisor` (`[P3B · SENTIMENT]`):
     - *Async Trigger:* Periodic background cadence every 3.0 hours (`sentiment_advisor_interval_h = 3.0`).
     - *Telemetry:* `cachedb/fear_greed_collect.json`, 24h market breadth (advancers/decliners), top trader long/short exposure.
     - *Output File:* `cachedb/sentiment_eval.json`.
     - *Regimes:*
       - **Market Bias:** `BULLISH` | `NEUTRAL` | `CAUTION` | `BEARISH`
       - **Recommended Action:** `ALLOW` | `TRIM_PROFITS` | `DEFENSIVE` | `HALT_NEW_BUYS`
       - **Risk Level:** `LOW` | `MODERATE` | `HIGH` | `EXTREME`
  3. `HighStakeGuard` (`[P3C · HIGH-STAKE]` / `GLLM1`):
     - *Pre-Trade Trigger:* Fires **for `BUY` orders $\ge$ `high_stake_min_notional_usd = 1500.0`**; `sell_high_stake_min_notional_usd = 0` leaves `SELL` unvetted. Orders below the threshold pass immediately with $0\text{ ms}$ latency (`ACCEPT`).
     - *Context Ingested:* Real-time synthesis of L2 orderbook imbalance, overhead whale walls, funding rates, whale OI positioning, Fear & Greed index, and current geopolitical threat state.
     - *Decisions:*
       - `APPROVED`: Allows execution (`ALLOW`, 100% scale).
       - `DOWNSCALE`: Reduces size (`DOWNSCALE_QTY`, suggested scale 25%–75%).
       - `REJECTED`: Vetoes order (`VETO_STOP`, 0% scale).
     - *Fallback Policy:* Configurable via `llm_fallback = allow | downscale | veto` on timeout (`llm_timeout_sec = 25.0`).

---

### Two-Lane Policy for `by=AI` Orders (crypto pairs)

Deterministic bots open positions and take profits behind the profit and trend gates. The autonomous AI executor
owns what they cannot decide: stop-losses, order corrections and exceptional entries. Its orders therefore run on
two lanes ([`autonomous_intent_gateway.py`](file:///home/predut/mptrade/orchestratorTrade/autonomous_intent_gateway.py),
`evaluate_ai_guard_lane` in [`ai_survival_guard.py`](file:///home/predut/mptrade/providers/ai_survival_guard.py)):

- **Guarded lane (default):** `Instrument.probe_entry_gates` evaluates read-only the short-trend gate `GT_S` for a
  `BUY` that can execute now and the same `G_PROF` reference the bots obey. A resting bid at least the venue profit
  margin below spot fills only on a further drop and skips the trend gate. An order that passes is placed.
- **Override lane:** an order refused by the profit gate is placed only when
  `confidence >= autonomous_trading_guard_override_min_confidence`. On `SELL` this is the stop-loss lane (an exit
  under its profit reference), which is not confidence-gated. A `SELL` that would execute at or over the reference
  but under the margin is `profit_below_margin`: a profit thinner than the margin, not a loss exit, refused at any
  confidence with the price at which it passes (5 of the AI's last 75 `SELL` evaluations on 9 Dec 2026, at +0.2% to
  +1.1%). A refused order below the override confidence is rejected with `ai_guard_lane(...)`. Malformed
  orders (`invalid_order`) and `trend_deferred` are non-overridable on both sides. A failed gate read
  (`gate_unavailable`) fails closed on `BUY` at any confidence (so a probe error can never bypass `GT_S`). On
  `SELL`, where the lot rule applies (`_is_sell_lot_scope`), it is **lot-scoped fail-closed** too (14 Dec 2026,
  lot-rule audit #1, operator profit-only rule): the gateway routes `gate_unavailable` through
  `_resolve_ai_sell_lot_scope` with `in_profit_qty = 0` (the profit gate is unreadable), so only the AI's own
  confirmed-stop lots may sell and operator/bot/xStock lots are held — a broken history read never lets an
  unjudged loss sale through. The own stop-loss is not trapped: it comes from the separately-read lot book, and an
  unreadable stop-scope counts as no stoppable lot (fail-closed). Before this, `gate_unavailable` skipped the lot
  scope and the SELL passed at full size on lane `gate_read_failure`, so a transient read error could realize a
  loss on operator buy&hold lots or Kraken xStocks. The pure `evaluate_ai_guard_lane` verdict still labels a SELL
  `gate_unavailable` as `gate_read_failure` (not a stop-loss override) for any non-lot-scope path.
- **The short-trend gate is never overridable:** a `trend_deferred` verdict rejects the `BUY` at any confidence
  (`NON_OVERRIDABLE_GATE_REASONS`). On the AI's orders of 2 Nov - 4 Dec 2026 this turned the worst case of the
  lanes (the model declaring the override confidence whenever a gate refuses) from a loss into a small gain.
  The former AI-only 5-minute acceleration gate was removed: over 180 days its condition showed no predictive value.
- **On-chain inflow brake:** a `BUY` on either lane is sized by `GI_ONCHAIN` exactly as a bot order is
  (`check_external_order_guards(..., only_guards=AI_BUY_SIZE_GUARDS)`): 0.5x while the 3-day BTC exchange netflow
  z-score is at or above `onchain_inflow_elevated_z`. It only shrinks the order (never below the gateway minimum
  notional) and records `size_guard_scaled` on the intent; a `SELL` is not touched. Reason (9 Dec 2026): the AI's
  29 `BUY` fills made under that state on 3-4 Dec (21.8k USD) hold 30% of the loss of its 115 `BUY` fills since
  25 Oct, each scored as sold at +1.35% or marked to market after 30 days.
- **Stablecoin supply brake (second leg of `GI_ONCHAIN`, bots and AI):** a crypto `BUY` is sized by
  `onchain_stable_shrink_scale` while the total USD stablecoin supply shrank over the last 7 days by more than
  `onchain_stable_shrink_pct` percent (`stablecoin_d7d_pct` in `onchain_flow_eval.json`, from the DefiLlama feed the
  on-chain collector already polls; dropped after 72h without a refresh). When an inflow tier is active too, the
  strictest scale applies. Reason (9 Dec 2026): on 43 coins over 2018-2026, dip buys made in that state stayed stuck
  7.0% of the time against 4.1%; the brake pays where capital is recycled through loss sales, which is how the AI
  trades (25 Oct - 9 Dec: 45 sales at +2.85%, 52 at -7.76%, every buy made while the supply was shrinking), and is
  neutral for bots that never sell at a loss.
- **Value zone (`GI_ONCHAIN`, bots and AI, 14 Dec 2026):** neither leg sizes a `BUY` while BTC MVRV (`mvrv` in
  `onchain_flow_eval.json`, the last CoinMetrics daily row that has it, dropped 72h after that day) is below
  `onchain_value_zone_mvrv`; the guard allows with reason `onchain_value_zone` and names the brake it waived.
  Reason: on BTC daily closes 2011-2026 (7 separate periods below 1, 781 days) a lot bought below 1 reached +9%
  within 180 days in 97% of cases and within a year in every case, against 81% and 87% above 1, and 99% against
  80% while the stablecoin supply was shrinking; on 35 other coins, by the BTC reading, 92% against 80%. A buyer
  with a stop (+2.85% / -7.76%, BTC hourly 2017-2026) made +1.35% a trade below 1 under a shrinking supply and
  -0.34% above 1; the same buyer on 35 other coins made +0.13% against -0.65% (30 of 35 coins better, but SOL,
  ADA, LINK and AVAX stay negative below 1), so on other coins the waiver is about neutral for a buyer with a
  stop and the gain is on BTC and for lots that are held. It is not a timing signal (the price fell a further 29-58% after the first day below 1 in four
  of the seven periods) and it adds no size: it only stops halving buys in the one state where the brakes were
  wrong. Scripts: DEV `~/exp/onchain/an_buy_signals*.py`. Tested and left out: sustained exchange outflows
  (z <= -0.8), which change neither the forward return since 2022 nor how long a lot stays open. The composite
  on-chain score (weights 0.60 / 0.27 / 0.13, risk level, `action_bias`, `max_position_multiplier`) was removed
  the same day: nothing had read it since the guard went live.
- **Risk budget:** `compute_symbol_risk_budget` ([`order_guard.py`](file:///home/predut/mptrade/order_guard.py)) caps a
  `BUY` at `autonomous_trading_risk_budget_nav_pct` of unified NAV per symbol per 24h, counting every buyer's fills
  plus resting bids. It binds when the position is underwater (price below the 24h volume-weighted buy price) or the
  order rides the override lane; an unreadable budget blocks the `BUY`. Resting bids the order replaces (its
  explicit `cancel_order_ids`, its own bids under `replace_open_orders`, bot bids it may preempt) are not counted
  as used, and their notional can always be re-used: a swap that adds no resting exposure is never blocked.
- **Bot and operator orders are not the AI's to cancel or replace.** Cancelling them does not work as a control:
  the owning bot re-places its order on its next loop. The one exception is a stop-loss: a `SELL` with
  `urgency="HIGH"` at the override confidence may cancel bot/operator `SELL` orders that lock the inventory it needs.
  A standalone `CANCEL` only removes `by=AI` orders. Every order removed this way is journaled on the intent
  (`replaced_orders`) with its price.
- **Who sells at a loss (lot ownership, 10 Dec 2026).** One rule for every seller: a sale closes only lots it is
  in profit against. `order_guard.lot_book` is the one lot book of a symbol, read by the gate, the exposure cap,
  the AI gateway and the audit: `open_lots` over the buys of the profit window, each with its owner (the durable
  intents name the AI's orders where the venue hides the client id). A sale closes the lots it cleared the margin
  against, cheapest first, then its owner's own lots, then the rest; a SELL book larger than the wallet, free plus
  locked and less what the isolated owners bought and still hold in their exit orders, loses its oldest lots
  (`held_base_qty`), and with them the dust this leaves of a lot (`LOT_DUST_RATIO`), unless it is the only one.
  `lot_reference` judges an order against the lots it would close: the `lots` profit
  reference mode cuts a SELL to the quantity in profit (`ProfitRefVerdict.qty_cap`, applied by `Instrument.place`
  through the late scale and by the AI gateway as a notional clamp). The exceptions are loss exits of a lot's own
  buyer: VExecutor's exit, rtrade's time limit, and the by=AI stop-loss, which closes only open lots the AI
  bought whose stop is confirmed by a closed bar (`evaluate_ai_stop_loss_scope`: the `invalidation_px` of the
  lot's BUY plan). `Instrument.place` holds every market SELL that skips the profit gate to the same rule
  (`_apply_loss_exit_scope`, 31 Dec 2026): it is cut to the seller's own lots plus those in profit
  (`order_guard.loss_exit_qty`), or refused as `profit_guard`; where the venue hides the client id the Order Ledger
  names the buyer. VExecutor also asks the book every cycle what is left of its lot (`unsold_lot_qty`) and cuts or
  cancels its resting exit: on 30 Dec 2026 others had sold its 7.7546 TAO in profit, and the exit would have sold as
  much of `tradeall`'s lots at a loss. The gate judges an order once, when it is placed, and the AI's limits go on
  resting for hours. `resting_sells.py`, called by the open-order pass of `order_executor_worker.py`, holds them
  against the book again every `RESTING_SELL_CHECK_SEC` (31 Dec 2026): the lowest price takes its lots first
  (`order_guard.resting_sell_cover`), and an order larger than what is left for it at two checks in a row is
  reduced in place where the venue can (Binance) and canceled otherwise. On 23 Dec 2026 an AI limit of 5.5779 TAO
  at 173.9 filled after `assetguardian` had sold part of the lot of 170.8 it was sized by, and took 1.4 of
  `tradeall`'s lot of 175.1. Two AI limits must not count one lot twice either: a new by=AI SELL leaves the lots
  that the AI's own SELLs at or under its price close
  (`AutonomousIntentGateway._resting_ai_sell_qty`). A bot's SELL is held to the full margin every time it is
  judged again (31 Dec 2026). A deferred one no longer passes at 0.15% in the second half of its time in the outbox
  (`order_retry_worker._prepare_retry_placement_kwargs`; a BUY still does), and `monitororder.py` moves a resting one
  only to a price that clears the margin over all it would close: `_reprice_clears_profit_reference` used to ask about
  the cheapest lot alone, and on 22 Dec 2026 it moved 0.6278 TAO to where 0.1812 closed at +1.09%.
  An rtrade lot that missed its market close joins the book as a lot like any
  other (`ISOLATED_LOT_HOLD_SEC`), so it leaves only in profit. No setting lets a seller close another buyer's lot at a loss: the list that allowed it and
  the stop kept for such positions (HELD plan lines, `ai_position_stop_state.json`) were removed on 14 Dec 2026,
  unused since the rule went live. Everything else is refused with the price at which a profit sale passes
  (`evaluate_ai_sell_lot_scope`). The AI plans on the same book: its prompt shows it on each position line
  (`sell_lots`, plus `sellable_usd` and `next_pass_px` while a lot is held back;
  `AutonomousIntentGateway.attach_sell_lots`) in place of the LIFO lot view, which named costs the gate does
  not judge by. The rule holds wherever the SELL reference is `lots`
  (`_is_sell_lot_scope`): Binance, Hyperliquid, Trading 212, and Kraken, whose tokenized shares can only be sold through the
  API and are therefore all lots the operator bought (`kraken_window_h` remembers them for 180 days). Before this rule the AI stop-loss lane closed any lot; since 6 Dec 95% of what
  it sold at a loss had been bought by bots or the operator, within minutes of a local low.
  The Trading 212 strategy sends its orders itself and cuts each SELL by the same book
  (`T212BrokerLifecycleMixin._permitted_sell_qty`, 24 Dec 2026): every lot in profit, whoever bought it, plus its own
  lots (`own_buys` in its state) when those are in profit taken together, as its average-cost take-profit needs. Held
  to each lot, the two-year replay on 16 shares kept about half of the gain.
  The rule is checked back from the fills once a day: `open_lots` records what each sale closed and the
  technical run reports any sale that closed another owner's lot under the margin
  (`orchestratorOS/lib/lot_book_audit.py`, the `Lot audit` line of its notification; `docs/OPERATIONS.md`).
  **Window extension 14d -> 180d on Binance/HL (14 Dec 2026, lot-rule audit #3, owner decision):** the default
  14d window (`default_window_h=336`) dropped old operator/bot buy&hold lots from the lot book, so a SELL with no
  lot in window passed unjudged at any price (91 real SELLs). `binance_window_h`/`hyperliquid_window_h` are now
  4320h (180d, aligning Kraken), keeping old lots judged profit-only. 180d is the knee of a real-fill window sweep
  (240/365/730d add ~nothing; 30d captures ~73% of the protection with minimal clamping). The counterfactual net
  P&L is marginal (+$781, dominated by held buy&hold bag marks) with ~-$2139 realized profit (BTC worse, TAO
  better): the owner chose the protection principle (the operator's no-loss-sale rule) over the marginal realized
  cost. T212 remembers three years, its whole fill history (`t212_window_h`, 24 Dec 2026): AVGO, bought by hand in
  June, had left the 180-day window, and the average cost that stands in for missing lots is gone after the next
  buy, so a SELL in profit on the new lot could have closed the operator's lots at a loss. Evidence:
  `offline/research/profit_window/sell_window_{replay,sweep,counterfactual}.py`.
- **Stop-loss deferral** (`evaluate_ai_stop_loss_deferral`): a by=AI stop-loss is rejected for the cycle in the
  first minutes after the US cash open and while the producer's 5-minute velocity shows a fall of at least one
  profit margin per window. On 2021-2026 one-minute data (BTC, ETH, SOL, TAO, ARB; `offline/research/v_patterns`
  on branch `claude/v-reversal-research`) selling into such a fall and buying back 20 minutes later lost in every
  symbol, and acceleration or braking added nothing. Missing kinematics never defer an exit.
- **Bot entries are controlled at entry:** every `assetguardian` drawdown-buy tier now passes the same guards as
  the first tier (profit gate, cascade/whale brake, LLM vetting above the high-stake threshold), instead of the
  deeper tiers bypassing them.

Equities and SELL-only tokenized xStocks keep their own policy. `0` in either key disables that part.

### Campaign anchor policy for AssetGuardian BUY ladders (owner, 14 Dec 2026)

Motivation: on 11 Dec 2026 neither TAO V-bottom (140.9 @09:50, 139.75 @17:00 EET) was bought. Two independent
blocks: the ~7% tier was already completed by the 4/5 Dec fills and campaigns only re-arm within
`AG_RECOVERY_RESET_PCT` of the peak; and the trigger drawdown used the **rolling 24h max**, which had slid
153.9 -> 149.3 by 17:00, so the same bottom read -6.4% instead of -9.2% and never crossed a tier. A rolling
reference also blinds the ladder in monotone declines: it follows the price down, so deep tiers never cross.

Policy (general, all symbols/venues): the BUY trigger measures drawdown from the campaign **high-water peak**
(`peak_price`, updates up only, stored per campaign); the recovery **reset keeps the rolling window max**
(`AG_REFERENCE_MINUTES_BACK`), so reset cadence is unchanged. The falling-knife brake re-arms the anchor to the
rolling max **without refilling budget or clearing completed tiers** once the campaign is older than
`AG_ANCHOR_MAX_AGE_SEC` (172800 = 48h) or the rolling max sits `AG_ANCHOR_DECAY_PCT` (10%) below the anchor
(`_rearm_campaign_anchor`). `AG_TIER_BAND_PCT` adds a one-sided tolerance band (pp) to tier triggers, floored at
`AG_RECOVERY_RESET_PCT + 0.5`; it ships at 0 (hard thresholds).

Evidence (`offline/research/assetguardian_campaigns/replay_campaigns.py`, 1-minute bars of TAOUSDC/BTCUSDC/
ARBUSDC/HYPEUSDC from the PROD 365d archive plus BTCUSDT/TAOUSDT 2021-2026 incl. the 2022 bear): the hybrid
anchor adds ~10% realized profit and one more caught dip episode vs the rolling reference, at ~10% more cash
deployed (owner chose depth aggression over capital aggression). Both brakes were inert on all six series
(campaigns reset via local recoveries first); they bind only in a monotone decline without local recoveries,
which is exactly the tail they cap. A 1pp band spent ~60-80% more cash EARLIER in the same decline (shallower
entries, more stuck lots) and missed the deeper V-bottom, so it stays off. Entry guards are unchanged: every
tier still passes `respect_guard=True` (profit gate, cascade/whale brake, LLM vetting).

Episode refill (owner, 14 Dec 2026, config-gated OFF): `AG_EPISODE_REFILL_SHARE` (0 = off, the default)
re-arms ALL tiers AND the per-tier budget once a campaign's decline retraces that fraction of its
peak->trough range (`_episode_refill_campaign`), re-anchoring the peak to the rolling max and restarting the
trough at the current price — a fresh episode inside the same unrecovered campaign. The campaign trough
(`trough_price`) is tracked per cycle; a new minimum persists on its own, while a campaign persisted before
this policy seeds in memory and rides the next legitimate save (no standalone per-cycle write, the I/O-dedup
invariant). Per-instrument enablement: `ag.refill_share` in instruments.conf (validated [0,1]) overrides the
fleet key, resolved once at load (`_episode_refill_share`). The recovery reset and the age/decay brake run
first and are unchanged; with share 0 the behavior is bit-identical to the pre-refill ladder.

Evidence (ep50/ep66 variants in the same replay harness, 150d of the four traded pairs): ep50 (0.50) added
+8.6% realized on TAO / +9.5% on ARB for +3.8%/+4.7% cash and +1-2 stuck lots, zero gain on BTC, and worse
efficiency on HYPE (same realized, +12% cash, +4 stuck); ep66 (0.66) was ~inert. It does NOT catch the second
V of a two-V day (50% of the whole campaign decline completes only after it), so it stays OFF fleet-wide;
enable selectively (e.g. TAO/ARB) only by owner decision. A vsignal-leg-based refill would catch the second V
but is unproven and multiplies capital in chop — not implemented.

Re-check on one finite account (14 Dec 2026, `replay_regimes.py`, results `regimes_by_year.csv`): the replay
above gave every campaign a fresh 10000 and compared realized profit only. Sized as live (tiers are shares of
the free cash at campaign creation), per calendar year 2021-2026 on public 1-minute klines of BTC, TAO, ARB,
HYPE, ETH and SOL, and judged on realized profit plus the open lots at year end: the year result follows the
year's direction under every policy; the high-water anchor changes it by about -1 pp of the account in a
falling year (14 of 14 at or below zero; TAO 2025 -4.7, TAO 2026 -3.4, HYPE 2026 -2.0, ARB 2026 -1.7) and by
+2.4 / +3.4 pp in the rising BTC years 2023 / 2024; ep50 on top of it changes TAO by -0.8 / 0.0 / -1.0 pp and
ARB by 0.0 / +1.3 / 0.0 / 0.0 pp. Re-arming a tier with the cash of its own profitable sale never fired on
the traded pairs after 2021. The episode refill stays OFF.

Deep-tier guard exemption (owner, 14 Dec 2026, config-gated): `AG_DEEP_TIER_GUARD_BYPASS` (empty = all guards
stay, the default) lists guard IDs to bypass on BUY tiers whose threshold is >= `AG_DEEP_TIER_MIN_PCT` (14.0).
`_submit_buy_tier` passes them as `extra_bypass_guards` to `buy_with_all_cash`, unioned with the standing
`G_QLIMIT1` bypass; `G_PROF` (profit-only rule) and `GI_WHALE` (real taker/OI flow) can NEVER be exempted
(`_parse_deep_tier_bypass` rejects them at load). Motivation: the Dec 1-14 Order Ledger shows guards blocked
591 assetguardian BUY attempts, but those are retries of only 23 distinct intents and **0 were permanently
blocked** — every blocked intent eventually submitted. Guards DELAY (TAO 11 Dec: defer_wait 05:01->06:45,
filled 143.9 vs 142.8 first attempt, +0.8%) and DOWNSCALE (tradeall TAO 11 Dec: 1.575 requested -> 0.7875
filled), they do not exclude deep entries. `GI_OBOOK` (resting ask walls) is spoof-able; `GI_WHALE` is not.
Exempt a guard on deep tiers only by explicit owner decision with rationale recorded here; measure the
counterfactual (how many blocked entries would have been profitable) before exempting `GI_OBOOK`.

### Hold Bias for `by=AI` Sales (owner, 10 Dec 2026)

On the symbols of `autonomous_trading_hold_bias_symbols` (HYPE, SPCX) a `by=AI` `SELL` that is in profit must
clear a floor that follows the symbol's own movement: `autonomous_trading_hold_bias_profit_adr_mult` (0.75) x
`adr_7d_pct`, the mean daily range of the seven days before the current bar, which
`long_horizon_evaluator.evaluate_symbol_long_horizon` publishes with `high_2d` in `long_horizon_collect.json`.
`evaluate_ai_hold_bias_sell_guard` in [`ai_survival_guard.py`](file:///home/predut/mptrade/providers/ai_survival_guard.py)
is pure; the gateway calls it before the lanes for every venue.

- **Cost:** inside the two-lane scope the reference of the profit gate (`Instrument.profit_reference_px`), the
  cost the lanes judge by; for a tokenized equity or a share the position's cost basis.
- **A sale under the cost** is a loss exit and is not this rule's; there is no count of sales per day.
- **Explosive fall:** the floor is lifted while the price is more than
  `autonomous_trading_hold_bias_fall_adr_mult` (1.0) x `adr_7d_pct` under `high_2d`.
- **Missing data:** an unknown cost or range lets the sale through, so an exit is never trapped.
- **Firm symbols** (owner, 22 Dec 2026): on `autonomous_trading_hold_bias_firm_symbols` (SPCX on Kraken and the
  xStocks adopted from it) none of these three exceptions applies. A `by=AI` sale clears the floor over the cost or
  is refused at any confidence; the owner sells the rest by hand. The sellers' margin keeps its raise there too.
- The refusal names the price at which the sale passes, rounded up, as the lanes do. Bots keep their own exits.
- **Every other seller** (bots, the operator's API orders) has a lower floor on the same symbols since 15 Dec
  2026: `order_guard.sell_margin_cfg` raises the SELL profit margin to `hold_bias_seller_profit_adr_mult` (0.5) x
  `adr_7d_pct`, with the same explosive-fall test (`is_hold_bias_explosive_fall`) and unknown-range rule; a BUY
  keeps the venue margin. `Instrument.place`, the gate probes, monitororder's reprice check and the prompt row
  read it; a margin the caller passes itself (only `tradeall`'s panic exit does, switched off) and an exit that bypasses
  the profit gate (VExecutor's and rtrade's own lots) are not raised. It is the owner's preference; the study
  of that day found no profit gain in it.
- **An order larger than the lots that clear the floor** is cut to them, as the lot rule cuts
  (`_hold_bias_keep_usd`; the intent records `hold_bias_clamped`), and is refused only when less than the minimum
  notional is left or the lots cannot be read. Until 15 Dec 2026 it was refused whole, because it answered to
  the dearest lot it reached.
- The prompt shows the same line: on a hold-bias symbol `attach_sell_lots` judges each lot of the position row
  with this guard as well (the lot itself as the cost inside the two-lane scope, the cost basis elsewhere), so
  `sellable_usd` and `next_pass_px` are what the gateway lets through (`_ai_sellable_lots` serves the row and
  the cut) and the row marks a price the floor sets with `(hold_bias floor)`. Before 15 Dec 2026 the row called a lot sellable from the 1.15% margin and the AI
  learned the floor only from refusals (8 refused HYPE sales on 12-14 Dec).

---

## 4. The Unified Brake System (`BrakeAction`)

Canonical definition in [`intelligence/internal/guards/guard_decision.py`](file:///home/predut/mptrade/intelligence/internal/guards/guard_decision.py):

| Brake Action | Execution Effect | Scale Range | Notification Label |
| :--- | :--- | :--- | :--- |
| **`ALLOW`** | Order proceeds unaltered | `1.0` (100%) | `🧭 ACCEPT` |
| **`DOWNSCALE_QTY`** | Scales down notional / quantity | `0.10` – `0.75` | `🛡 SCALE {pct}%` |
| **`DEFER_WAIT`** | Defers execution in worker retry queue | `0.0` (transient) | `🛡 DEFER` |
| **`VETO_STOP`** | Immediate rejection of order intent | `0.0` (0%) | `🛡 BLOCK` |
| **`HALT_SYSTEM`** | Emergency kill switch (halts all engine activity) | `0.0` | `🛑 EMERGENCY HALT` |

### Guard Operation Modes ([`order_guard.conf`](file:///home/predut/mptrade/order_guard.conf))
* **`off`**: Guard is bypassed completely (zero evaluations).
* **`shadow`**: Guard runs full analytics, logs actions, and dispatches push alerts on phone (`shadow_notify = 1`), but **does not alter or block** real orders.
* **`enforce`**: Guard actively intervenes in live order routing (vetoes, scales, or defers).

### Composition & Priority Rules
1. **Veto Precedence (Fail-Closed):** If any guard (P1, P2, or P3) returns `VETO_STOP`, the order is blocked immediately.
2. **Compound Downscaling:** Multiple downscale recommendations compound conservatively:
   $$\text{Final Scale} = \min(\text{Scale}_{\text{P1}}, \text{Scale}_{\text{P2}}, \text{Scale}_{\text{P3}})$$
3. **Transient Deferral:** `DEFER_WAIT` routes the order into [`order_retry.py`](file:///home/predut/mptrade/order_retry.py), re-checking micro conditions on each cycle rather than discarding intent permanently.

### Explicit Profit-Guard Verdict Propagation (`ProfitGuardVerdict`)
* `order_guard.evaluate_profit_guard()` returns an explicit `ProfitGuardVerdict(allowed, reason, suggested_scale, profit_depth, intel_reason)` directly to `Instrument.place()`, eliminating thread-local side channels for `profit_depth` and `suggested_scale`. Deep-profit `SELL` partial exits (`profit_release_scale = 0.50`) therefore apply consistently even when `regime_context` is `None`.

---

## 5. Telemetry & Cache Storage Standard (`cachedb/`)

To decouple heavy network ingestion from microsecond trading loops, cache files follow a strict Single Source of Truth (SSOT) convention:
* **`*_collect.json`**: Raw telemetry collected from external feeds (orderbooks, rates, feeds).
* **`*_eval.json`**: Evaluated analytical synthesis produced by intelligence engines.

```text
cachedb/
├── orderbook_depth_collect.json     # P2: Spot top-20 bids/asks depth & wall detection
├── funding_rates_collect.json       # P2: Binance/Perp funding rate telemetry
├── whale_oi_collect.json            # P2: Open interest & whale net position telemetry
├── fear_greed_collect.json          # P3: Fear & Greed index (0-100)
├── news_feed_collect.json           # P3: Raw multi-source international news headlines
├── sentiment_eval.json      # P3: Sentiment Advisor evaluation (3.0h LLM cycle)
└── geopolitical_eval.json    # P3: Geopolitical threat assessment (4.5h LLM cycle)
```

---

## 6. Notification & Alerting Engine ([`notify_engine/`](file:///home/predut/mptrade/notify_engine/))

All bot and guard alerts flow through `notify_engine.ntfyapi.notify` into dedicated ntfy topics with deduplication and email mirroring:

| Category | Source Key | Ntfy Topic | Purpose & Policy |
| :--- | :--- | :--- | :--- |
| **GUARD** | `order_guard` | `ntfy-guard-1978` | P2 (Orderbook, Funding, Whale) and P3 High-Stake alerts. 30m per-symbol cooldown. |
| **MACRO** | `macro_shadow` | `ntfy-macro-1978` | P3 Sentiment Advisor regimes and P3 Geopolitical Threat changes. |
| **TRADES** | `tradeall`, `monitortrades` | `ntfy-trades-1978` | Live executions, position scaling, take-profit triggers. |
| **PRICE** | `pricewatcher` | `ntfy-price-1978` | Key price threshold breakouts and trend reversals. |
| **ERROR** | `watchdog`, OS scripts | `ntfy-error-1978` | System errors; only the critical ones are mirrored to SMTP Email via [`ntfymailer.py`](file:///home/predut/mptrade/notify_engine/ntfymailer.py). |
| **SERVER** | `orchestrator`, `deadman` | `ntfy-server-1978` | Daemon lifecycle, config reload notifications, and deadman/heartbeat monitoring. |

### Standard Alert Format
* **Title:** Direct and action-oriented: `🛡 [{PILLAR} · {GUARD}] {ACTION} {SIDE} {SYMBOL}`
* **Line 1 (Order Parameters):** `Order: {SIDE} {QTY} {SYMBOL} @ ${PRICE} · €{NOTIONAL} (Scale: {SCALE}%)`
* **Line 2 (Secondary Metrics):** `Imbalance: {BIDS}% bids vs {ASKS}% asks | Overhead Wall: ${WALL} @ ${PRICE}`
* **Line 3 (Concise Rationale):** `Reason: {1-2 sentence clean explanation without redundant prefixes}`

---

## 7. Antigravity OS Integration & Housekeeping

* **Dual Workspace Isolation:**
  - `mptrade` (`3ed4aa5d-...`): Protected interactive user engineering workspace.
  - `autonommptrade` (`f5f9d01f-...`): Sandboxed background bot workspace for automated LLM queries.
* **Permanent topic threads (`orchestratorOS/agy/`):**
  - Autonomous LLM calls run through the isolated `agy-bot` store (`AGY_BOT_HOME`). Each topic in `orchestratorOS/agy/topics.py` (`TOPIC_SPECS`) owns one permanent conversation (fixed id and name), compacted in place with `/compact` every `LLM_TOPIC_COMPACT_STEPS` steps.
  - `TopicSpec` capabilities: only `auto_cryptotrade_executor` (24/7 crypto) and `auto_sharetrade_executor` (US RTH equities) may trade, by submitting decisions to `AutonomousIntentGateway.submit()`, the single choke point for config, clamping, and the effective shadow/enforce mode. Only `auto_technical_repair` may apply verified self-heal patches.
  - `orchestratorOS/agy/ui_mirror.py` mirrors topic threads into the Web UI store; `manage_agy.sh ui-sync` (cron */5) surfaces them through an idle-gated daemon restart (`agy_store_fix.py ui-sync-check`).
* **Automated Retention Management:**
  - Automated autonomous threads older than `CLI_THREAD_RETENTION_DAYS` are pruned via cron by `orchestratorOS/admin/prune_llm_threads.py`; topic threads and manual engineering discussions in `mptrade` are always preserved.

---

## 8. In-Trade Fortress: `PositionExitManager` (MHDSL & MDHTP Mirror State Machine)

While `order_guard.py` acts as the **Pre-Trade Fortress** (vetoing or scaling incoming order intents), [`strategies/position_exit_manager.py`](file:///home/predut/mptrade/strategies/position_exit_manager.py) acts as the **In-Trade Fortress** across all fleet engines (`strategies/spot_engine.py`, `monitortrades.py`, and `t212/strategy.py`).

`PositionExitManager` implements a mathematically symmetrical state machine governing position exits and post-exit re-entries:

```mermaid
flowchart TD
    subgraph SMMirror ["PositionExitManager: Mathematical Mirror State Machine"]
        direction TB
        subgraph MDHTP ["Take-Profit (MDHTP)"]
            TP0["Priority 0: Hard TP Spike\n(Partial Sell e.g. +20%)"] --> TP1["Priority 1: Trend Riding\n(Trend UP: Hold & Track Peak)"]
            TP1 --> TP2["Priority 2: Guaranteed Profit Floor\n(Protect min profit floor e.g. 0.8%)"]
            TP2 --> TP3["Priority 3: Dynamic Micro-Trailing\n(k=1.5 Volatility Pullback from Peak)"]
            TP3 --> TP4["Priority 4: Stagnation Timeout\n(18m without fresh peak)"]
            TP4 --> TP5["Priority 5: Trend Reversal\n(Trend turns down -> Market Exit)"]
        end

        subgraph MHDSL ["Stop-Loss (MHDSL)"]
            SL1["Priority 1: Hard Disaster Floor\n(max(ratio, vol_1h * 0.85, 0.8%), capped 15%)\nMonotonic Ratchet: never loosens"] --> SL2["Priority 2: Bounce Protection\n(Trend UP: Defer up to 220s)"]
            SL2 --> SL2A["Structural Breakdown\n(Break below prior swing low)"]
            SL2 --> SL2B["Bounce Rollover\n(Dynamic Ratchet on Pullback)"]
            SL2 --> SL2C["Bounce Timeout\n(220s elapsed without recovery)"]
            SL2 --> SL3["Priority 3: Smart SL Controller\n(Whale Absorption Filter)"]
        end
    end

    subgraph PostExit ["Symmetrical Re-Entry Mirror (MHDRE)"]
        MDHTP -->|Post-TP / Sale| RE_TP["TP Re-entry Mirror\n• Bull: Waits for healthy pullback from peak\n• Range: Requires discount drop below last sale"]
        MHDSL -->|Post-STOP| RE_SL["SL Re-entry Mirror\n• Tracks trough low\n• Confirmed recovery bounce above trough\n• Anti-Rollover Ratchet & Bear Trend Gate"]
    end
```

### Mathematical Symmetry Matrix

| Dimension | Take-Profit (MDHTP) | Stop-Loss (MHDSL) | Re-Entry Mirror (MHDRE) |
| :--- | :--- | :--- | :--- |
| **Zone Trigger** | $\text{Gain} \ge \text{gain\_threshold}$ | $\text{Loss} \ge \text{lost\_threshold}$ | Post-sale price evaluation |
| **Circuit Breaker** | Hard TP spike partial sell & guaranteed profit floor | Hard disaster floor ($\sigma_{1h}$ scaled, capped 15%) bypassing all deferrals | Stale barrier TTL expiration |
| **Trend Deferral** | Ride uptrend without premature exit | Defer stop on active uptrend, watch recovery | In bull trend, wait for pullback from peak |
| **Micro-Trailing** | Pullback from peak ($k=1.5 \times \text{vol}_{1h}$) | Bounce rollover from recovery peak | Anti-rollover ratchet on post-stop recovery bounce |
| **Dynamic Ratchet** | Tightens trail as profit expands | Tightens allowed pullback as bounce recovery expands (Monotonic Floor) | Rollover clamp prevents re-entry if bounce fails |
| **Timeout Guard** | 18-minute (1080s) stagnation timeout | 220-second bounce watch timeout | TTL decay on last sale barrier |

### Strict Isolation & Non-Interference
1. **Zero Cross-Contamination:** Stop-Loss evaluation and Take-Profit evaluation use isolated in-memory state dictionaries (`sl_bounce_state` vs `tp_ride_state`).
2. **Sequential Priority Gate:** In profit or neutral territory, Stop-Loss triggers are unreachable ($P_{\text{loss}} \le 0$). Take-Profit exits run autonomously with proven volatility trailing.
3. **Atomic Rollback:** If Stop-Loss triggers an emergency liquidation in `monitortrades.py`, open resting TP limit orders are preserved if placement is deferred by trend, and restored atomically if placement fails.
4. **Capped Disaster Buffer & Monotonic Floor:** `sl_disaster_buffer_max_pct = 0.15` (15% decimal) caps disaster buffer expansion under extreme volatility spikes. Once armed, the disaster floor operates monotonically and never loosens upward in loss.
5. **SSOT Volatility Normalization:** `intelligence.internal.state.volatility` standardizes ratio vs percentage conversions across all exit engines, preventing scaling mismatches.

---

## 9. Supervisor Prompt Sanity Invariants (Anti-Phantom NAV Conservation)

[`intelligence/sentiment/evaluators/prompt_invariants_evaluator.py`](file:///home/predut/mptrade/intelligence/sentiment/evaluators/prompt_invariants_evaluator.py) is a pure, zero-I/O validator run before every supervisor LLM call (and in CI via `verify_tools/audit_prompt_invariants.py`). It is **observational**: it logs `[PROMPT_INVARIANT_VIOLATION]` and never blocks or alters an order. One of its cross-cycle checks is `TEMPORAL_NAV_JUMP_CONSERVATION`, an **anti-phantom** guard on the portfolio NAV reported in the prompt.

### What the check protects against

Between two consecutive snapshots the reported NAV must be explainable by mark-to-market on held positions plus confirmed external cashflow:

```
residual = (cur_nav - prev_nav - confirmed_cashflow_usd) - MTM_held
MTM_held = sum(0.5 * (prev_qty + cur_qty) * (cur_px - prev_px))   # over tracked positions
flag if abs(residual) > tol
```

A large residual with **no** trading activity and **no** external deposit/withdrawal means the prompt is reporting a NAV that does not reconcile to cash + positions — a phantom balance / computation bug. This is the signal we must keep.

### Why manual exchange-app trades produced false positives (owner, 11 Dec 2026)

The operator also places orders manually from the Binance Android app (ledger `owner=manual`, `ORPHAN_ADOPTED`, client ids `and_*`). Those fills move real cash, but the **base leg reconciles outside the AI lot book**, so the prompt's tracked `tradable_positions` can lag the cash leg. Around such a fill the reported NAV can shift by up to the **fill notional** (e.g. a manual HYPE sell of ~$1,023 on 10 Dec produced `residual=+$1,022.98`), even though the unified `nav_history_state.json` series stayed smooth. The previous tolerance bump on `fill_occurred` was a fixed `max($10, 0.5% * prev_nav)` (~$73 at $14.7k NAV) — far below a large manual trade — so genuine trading was repeatedly flagged as phantom (cosmetic `[ERROR]` log noise, 8 hits on 11 Dec, 3 on 9-10 Dec).

### The fix: notional-scaled slack around a real fill (detection preserved)

- [`providers/intent_telemetry.py`](file:///home/predut/mptrade/providers/intent_telemetry.py) `extract_latest_execution_event` (SSOT parser over `recent_orders` + `last_cycle_execution_status`) now returns `(latest_ts, latest_fill_notional_usd)`, the `qty * price` of the confirmed fill leg that set `latest_ts`. `extract_latest_execution_event_ts` is a thin timestamp-only wrapper, so the delta-gate wakeup path is unchanged.
- The temporal anchor carries `latest_fill_notional_usd`; the conservation tolerance becomes:

```
tol = max($25, 1.5% * prev_nav)
    + (max($10, 0.5% * prev_nav, cur_fill_notional) if a new fill occurred else 0)
```

**Rationale:** a confirmed fill in the interval is a *real* balance movement, so a NAV shift up to its notional is explained trading, not a phantom. The slack is widened **only** when `cur.latest_fill_ts > prev.latest_fill_ts` (a new fill landed between the snapshots) and only up to that fill's notional. Intervals with **no** new fill keep the strict tolerance, and a jump that **exceeds** the fill notional still flags — so the genuine anti-phantom detection is preserved, not removed. We deliberately did **not** delete or blanket-disable the check: silencing it outright would hide real phantom NAV bugs ("nu mai sare in ochi"). The notional proxy is the single latest fill (cycles are ~6 min, manual trades occasional); summing every in-interval fill would over-widen and weaken detection, so it is intentionally bounded.

**Test:** `tests/test_prompt_invariants.py::test_nav_jump_conservation_explains_real_fill_notional` — a $1,000 NAV jump with a confirmed MANUAL fill of $1,000 notional passes; the identical jump with no new fill is still flagged `TEMPORAL_NAV_JUMP_CONSERVATION`.

### Root cause: the prompt NAV must be whole-account, not registry-only (owner, 11 Dec 2026)

The notional-scaled slack above treats the *symptom* (a real fill shifts NAV). The *root cause* of the 10 Dec phantom jumps (`-1980`, `±487`) was that the prompt's Unified NAV was **instrument-driven**: `invested` summed only `tradable_positions` and `locked_quote_usd` only tradable open orders. The operator's manual holdings and resting orders on coins **outside `instruments.conf`** (e.g. HYPE on Binance, which is registered only on Hyperliquid) were invisible — free cash dropped when a manual order locked USDC, but neither `locked` nor `invested` grew, so NAV jumped with no MTM and no fill. The unified `nav_history_state.json` (balance-cache driven) stayed smooth the whole time, proving the capital never moved.

**Principle:** the instrument registry gates **trading** (what bots/AI may buy/sell), not **visibility** (what counts in NAV). NAV and quote cash are venue-level facts and must come from the balance-cache SSOT, which holds every asset on the account.

Fix chain (all live-verified on PROD, ~30 clean cycles):
- `0de4a2c7` — runtime quote cash reports the **venue-reflected lock** (`max(open-orders notional, reflected + synthetic_deduct)`), covering orders on any instrument; risk engine adopts the whole-account balance NAV.
- `996be0b2` — reconcile the prompt's `Total Binance live_reconciled` headline to the risk engine `venues(binance)` so `Section1.VenueReconciled` parity holds; the `excl. BNB fee reserve` note only applies to the instrument-only view.
- `3e5585c5` — **single-source** NAV: `nav_history_store.load_whole_account_nav_point` merges the runtime tradable view (`positions`/`quote_cash`) with the balance caches in ONE `compute_venue_nav_breakdown` call. The earlier `load_live_nav_point` mixed disk cash (read at T2) with runtime free/locked (T1); the producer refreshes balances mid-cycle and `nav_tol_usd=0.05` is unforgiving, so it fired **real** `NAV_CONSERVATION` violations (19:12/19:18). The risk engine now adds only the per-venue **unregistered-holdings value** (`unregistered_positions.value_usd`), keeping the tradable leg on runtime prices and cash on the runtime leg, so `NAV == invested + free + locked` and the per-venue sums hold by construction. Additive-only: a partial/stale cache can undercount but never collapse NAV.
- `635798df` — **general unregistered MTM**: `compute_venue_nav_breakdown` exposes disk-only holdings as `unregistered_positions` (venue/symbol/qty/px); `extract_temporal_invariant_anchor` includes them so `TEMPORAL_NAV_JUMP_CONSERVATION` explains their price moves for **any priced coin without per-instrument registration** (peak-monotonicity skips them — no `avg_cost`/`peak_px`). This matters for large manual holdings (41.244 HYPE/Binance ~$2.4k: a >9.6% move in one 6-min cycle would otherwise exceed the ~$237 tolerance).

**Tests:** `test_audit_fixes_regression.py::test_unregistered_manual_order_lock_conserved_in_runtime_cash`, `::test_risk_engine_unified_nav_adopts_whole_account_balance_nav`, `::test_temporal_anchor_explains_unregistered_holding_mtm` (each with a control proving the pre-fix failure); `test_nav_drawdown.py::test_macro_snapshot_whole_account_nav_reconciles_binance_live_equity_parity`.

### Known latent limitations (documented, not active)

- **No-price-feed coins:** a manually held coin registered on **no** venue has no price, so its position values at 0 in NAV (cash/locked are still counted generally). Registering it **observe-only** on any venue gives it a price feed and a position card without enabling trading. This is a valuation gap, not an invariant bug. Since 22 Dec 2026 the coherence watchdog surfaces it deterministically (next subsection).
- **B — Hyperliquid `SpotPerpVenueParity`:** for unregistered HL holdings the additive `venues(hyperliquid)` would diverge from the instrument-only `hl_ro` Spot/Perp equity headline. **Dormant** today (HL holdings are registered HYPE, perp=0). A general fix must reconcile all `hl_ro` components (`free_cash`/`locked`/`qty`/`value` + `live_reconciled_spot`/`total_equity`) and address a pre-existing perp nuance (`venues(hyperliquid)` is spot-only while equity is spot+perp). Deferred until manual trading on unregistered HL coins is actually introduced (owner has no such plan currently).
- **Ghost manual orders in `orders_active` (fixed 22 Dec 2026, operator-approved):** app-cancelled manual orders on a symbol no bot trades there (HYPE/Binance) stayed `OPEN` in `orders_active.json`, because the network-free reconciler closes a vanished order only after a complete open-order list of its symbol (`UnifiedOrderBookEvidence.proves_symbol_absent`) and the producer polls **registry symbols only**. The insertion point is isolated from the shared account-cache sync loop: `bapi_ws_bridge.journal_ended_order_from_execution_report` appends a `STATUS` event (`src=user_stream`) for every Binance order that ended without a full fill, and the reconciler closes exactly that order. The absence rule itself is unchanged. Remaining gap: a cancel that happens while the user-data stream is down is not journaled.
- **`synthetic_deduct` free/locked split window (pre-existing, deferred):** when unregistered resting locks inflate a venue's reflected locked above the tradable open-order notional, `BalanceSnapshotRecord.synthetic_deduct = min(pre, max(0, total_locked - reflected))` caps to 0, so tradable pre-balance orders are not subtracted from runtime `free` (slight `free`/`max_buy` overstatement in a narrow transient window). The NAV **sum stays conserved** (no invariant violations); the venue rejects any over-sized order. The two cases (reprice with the pre-balance order already reflected vs unregistered-inflated reflected) are indistinguishable from aggregates alone, so a correct general fix needs reliable per-order reflection data — which the ghost fix above now makes possible. Still deferred.

### Deterministic NAV coherence watchdog (22 Dec 2026, operator-approved)

**Motivation.** On 17 Dec 2026 the operator bought 23.175 NVDAx on Kraken while the symbol had no price feed:
the ~3,023 USD of cash paid read as a **-18.24% 7-day drawdown**, and the first price on 22 Dec read as a
**+20.78% daily return**. `d33750ae` removed the metric distortion (steps whose unpriced quantities change are
marked `repriced_venues` and excluded from return/drawdown/Sharpe), but nothing surfaced the root condition —
a material holding without a price — and the daily NAV drawdown guard still emitted six `dd=-17%` warnings on
17-18 Dec (shadow mode, orders allowed). A health audit the same day checked freshness/coherence/tracebacks and
missed it: every mechanical check was green because the pipeline recorded the cash-out faithfully. The operator
asked for a deterministic gate in the existing cross-check ("garda determinista ... cross check-ul de coerenta").

**Design.** `providers/nav_drawdown.py::evaluate_nav_coherence_problems` is pure over `(points, config)` and has one
threshold, the daily NAV drawdown limit of `order_guard.conf` (`autonomous_trading_daily_nav_dd_limit_pct`, 5%).
A state and an event are two different problems:

- **What NAV misses (`nav_unpriced_holdings`)** is a state. It is reported while the holdings without a price have
  cost at least a fifth of the limit (1% of NAV), however small each order was, and ends with the first price or
  with the sale. The fix is an observe-only registration in `instruments.conf`.
- **What moved NAV (`nav_step_unexplained`)** is an event: one interval worth the whole daily limit, less its
  confirmed cashflow and its flow into holdings without a price. It is reported for one hour
  (`DEFAULT_NAV_STEP_ALERT_SEC`, four cron runs) with the venue that moved the most and the `cash=` and `invested=`
  parts: cash alone is a deposit, a withdrawal or a wrong balance, invested alone is a market move or a wrong price.
  A changed venue set explains it. So does another venue receiving the amount within 24h (a transfer); the same
  venue losing and regaining it is a wrong balance (14 Dec, 1,270 USD for ten minutes) and stays reported.

**Flow of a holding without a price.** `_settle_unpriced_holdings` compares every new point with the last recorded
one. Per venue, the part of the NAV change that the holdings priced at both points do not explain is the flow
(`unpriced_flow_usd`): the cash paid for such a holding (-), or its proceeds or its whole value once a price arrives
(+). Return, drawdown and Sharpe leave out exactly this amount, so the market move of the same interval still counts.
NAV can fall only for a holding that grew and rise only for one that shrank; any other change is not theirs and stays
in the step. The cash paid adds up in `unpriced_cost_usd`. The quantities, values and costs it needs are kept on the
newest point only. Points of 17 and 22 Dec carry the older `repriced_venues` tag without an amount: their whole
interval stays excluded.

`verify_tools/check_cache_coherence.py` section 6 (`check_nav_coherence`, read-only, default workspace only) adds the
live point, takes the cost from the cached fills where the venue keeps them (exact, and known for holdings bought
before the running cost existed), and prints every holding without a price, so dust stays visible without alarming.
Problems join the existing `ERROR: cache_coherence PROBLEMS` line, which `technical_repair_ssot` already harvests;
their text holds no figure that changes from run to run, so a lasting problem stays one entry there.

**Why it was rewritten (24 Dec 2026).** The first version judged steps only, for 24h each. It repeated both NVDAx
steps in 52 runs after the price had arrived, and would have gone silent after a day with a holding still unpriced.
It never saw a holding bought in orders under 5% or before the history began: AVGO on Trading 212 (418 USD, 2.3% of
NAV, bought in June) passed as OK; the rewritten check found it and it was registered the same day (`[T212_AVGO]`).
Every deposit or transfer was a problem for a day. And `d33750ae` excluded the whole interval for any change of an
unpriced quantity, so a real 8% fall read as 0% when a dust balance earned interest in the same ten minutes.

**Limits.** No cache records deposits and withdrawals (`confirmed_cashflow_usd` has no producer): one of 5% or more is
reported for an hour and counts in the return. A holding without cached fills, bought before the running cost
existed, has no known cost: it is listed, not flagged. Two such holdings bought on one venue within the same ten
minutes are booked on the one that grew the most.

**Tests.** `test_nav_drawdown.py::test_unpriced_holding_bought_and_later_priced_is_neither_loss_nor_profit`,
`::test_real_loss_counts_while_a_dust_holding_without_a_price_changes`,
`::test_unpriced_holding_bought_in_small_orders_is_missing_until_it_is_sold`,
`::test_nav_coherence_flags_unexplained_material_steps_only`,
`::test_nav_step_alarm_ends_with_the_transfer_or_after_an_hour`,
`::test_points_recorded_before_the_flow_amount_stay_excluded`;
`test_cross_cache_coherence.py::test_check_nav_coherence_values_unpriced_holdings_from_their_fills`.

### Cross-component consistency audit (22 Dec 2026): identity, ownership, time and valuation

A read-only audit reproduced eight cases where components interpreted the same financial state by different
rules although each looked correct in isolation. All eight were verified on `e14025e4` and fixed together;
each regression was proven to fail on the unfixed code. The unifying principle: **one convention per fact** —
the lot book closes by one margin, a plan answers to one order identity, time is validated before valuation,
and recovery never depends on a fresh-submission input.

- **Lot book reconstruction is history, not a verdict (P1).** `evaluate_math_profit_reference` mode `lots`
  reconstructed the open-lot book with the *candidate's* dynamic hold-bias margin, so the same history closed
  different lots at different candidate prices: BUY tradeall 1@100 + BUY manual 1@110 + SELL manual 1@102 left
  the manual 110 lot in `Instrument.open_lots`, yet a SELL at 106 passed against a 100 lot the common book no
  longer held. The book now closes by the **venue margin** everywhere, and the gate and `Instrument.open_lots`
  build it in one function (`order_guard.lot_book`); the dynamic threshold judges only the candidate in
  `lot_reference`. The gate's own copy also missed the AI orders whose client id the venue hides: on TAOUSDC it
  booked part of their sales against the October lots of an equally unnamed buyer, so 1.41 TAO bought near 288
  were missing from its book. Invariant: changing the current price or ADR may change the sell decision, never the owner,
  quantity or cost of historical lots.
- **A stop-loss plan answers to the lot's own order identity (P1).** `index_intents_by_order_id` was global:
  Binance and Kraken both number orders from 1, so a Kraken intent with the same venue-native id overwrote the
  Binance lot's BUY plan and the gateway authorized a loss sale by a stranger's invalidation level, depending on
  the file order of the intents. The index now requires the lot's venue and symbol, so a namesake's plan is never
  in it (one scope rule, `_in_scope`, shared with `collect_known_ai_order_ids`).
- **Temporal admission precedes NAV valuation (P1).** A single-candidate live quote was accepted without any
  timestamp check (and an all-future candidate pool fell back to unvalidated prices), so one HYPE tick dated
  30 days ahead at $999 marked 10 HYPE up to $9,990 and widened the 20% symbol cap's BTC budget from $730 to
  $2,500 on a $3,650 account. The price cache now refuses a tick dated past now + 60s on entry (`push_price`), and
  `compute_venue_nav_breakdown` holds every quote to the same bound (a missing ts stays admissible), a single
  candidate and a caller without a clock included. A lagging host clock costs no good price: the stream dates a
  tick that runs ahead of the clock by its arrival (`PublicPriceStreamBase._normalize_tick_timestamp_ms`), so the
  bots, which refuse a price dated over 5s ahead, still read it. An inadmissible quote falls back to the position's
  persisted valuation — it can undercount, never inflate a BUY budget. The symbol-cap regression exercises NAV + lots +
  sizing together on a real workspace.
- **Recovery before fresh-submission validation (P1).** `process_intent` validated the live price before
  reconciling a resumed `PENDING_EXECUTION` intent, so a price-feed outage rejected it terminally
  (`REJECTED_PRICE_UNAVAILABLE`) while its order sat filled at the venue, unadopted. Reconciliation by
  `client_order_id` now runs **before** price validation: adopting an existing venue order needs no live price.
- **Balance chronology: arrival clock + full-verification tombstone (P2).** Far-future distrust was judged
  against the snapshot's observation time, so a REST response delayed 61s replaced a newer WS balance (the
  delta looked "far future" relative to the request time). Distrust now uses the **arrival clock**. And because
  a full snapshot's ghost removal leaves no per-asset trace, a WS delta 1s older than the snapshot resurrected
  a sold-out asset; `full_verified_ts` keeps the last **full** verification's time (unlike `verified_ts`, which
  partial WS refreshes also advance) and an older observation cannot reintroduce an absent asset.
- **Only quantity dust completes a partly sold tier (P2).** AssetGuardian used `is_terminal_filter_refusal`
  (which includes price-band and tick-grid refusals) to decide the rest of a guard-cut SELL tier was unplaceable:
  a rest refused at 110.5 over a 110 limit completed the tier and was never proposed again at 109.5.
  `is_quantity_dust_refusal` is a strict subset — min-notional/lot-size/zero-quantity only; a price-dependent
  refusal keeps the rest proposed. The terminal patterns are built on the dust ones, so a raw venue `LOT_SIZE`
  refusal is terminal too and the outbox no longer retries it unchanged.
- **One record load per evaluation (P2).** The gateway's hold-bias lot lane re-read `long_horizon_collect.json`
  per lot through `sell_margin_cfg` (13 reads for 12 HYPE lots). `sell_margin_cfg` accepts the already-loaded
  record; the per-lot margin stays a pure computation over it.
- **Chronological replay fidelity (P3).** Kraken `shadow_live` stripped bar timestamps before the replay, so a
  uniform 5m step aged TTLs differently from the real clock (Kraken skips empty minutes). The window and forward
  evaluations now hand the bars' real timestamps (and the warmup's) to `run_replay`, matching the CLI backtest.

