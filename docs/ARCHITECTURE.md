# ARCHITECTURE — decoupling and providers (reference notes)

A design snapshot (mid-2026). Check the specifics in the code.

## Shared runtime helpers

`botcore.py` is the single source for `.env`, numeric conversions, single-instance
locking, the clock/log and the stdlib HTTP transport (`GET`, JSON, form and generic
methods). `kraken/common.py`, `hyperliquid/common.py` and
`t212/common.py` keep only genuine display or runtime particularities and
re-export the old API for compatibility.

`notify_engine/ntfyapi.py` (`bind_notify()`) centralises how the symbol is chosen from the environment.
The per-venue `notify.py` files are thin shims, still needed for the historical
entrypoints; ntfy/email routing remains a single implementation. The same component
applies deduplication and persistent daily budgets across processes (by default ntfy 100
with 20 reserved for urgent alerts; email 40 with 10 reserved). The runtime state lives in
`statedb/system/notification_delivery_state.json` and resets daily at UTC midnight.

## A shared engine, separate entrypoints

Separating the live entrypoint from the offline one does not mean two strategies:

```text
                         shared strategy engine
                        /                      \
live entrypoint ─► real StrategyExecutor   replay entrypoint ─► OHLC executor
  config/secrets     orders/reconciliation     dataset/hash       fill model/report
  loop/heartbeat     persistent state          no private network controlled state
```

The engine, the rules, the parameters and the financial transitions must be imported from
the same module. Only orchestration and capabilities are separated: the offline process
gets no client with trading rights, and the live process contains no dataset selection or
research metrics. A shared renderer can be used by two thin live/offline entrypoints
without duplicating the logic.

## Ownership inventory and execution audit

The system uses no allocation ledger while the accounts are isolated and execution
overlaps are rare. Two read-only tools cover the current need:

- the execution audit: who requested the order, on which venue/symbol, why, what status and fill it got;
- `verify_tools/ownership_inventory.py`: which owner may execute on each
  `venue + account_ref + symbol`, and where configured or running overlaps exist.

The inventory neither reads nor displays keys, blocks no orders and changes nothing live.
An explicit, non-sensitive `account_ref` can be set per owner or through
`ownership.account_ref` on an instrument; the fallback is `<venue>:default`.
Two primary strategies from the same coordinated pipeline are only `INFO`; two
independent execution domains on the same key are a `WARNING`.

```bash
.venv/bin/python verify_tools/ownership_inventory.py
.venv/bin/python verify_tools/ownership_inventory.py --running
.venv/bin/python verify_tools/ownership_inventory.py --running --json
```

The ledger is reconsidered only if frequent trading from several independent processes on
the same balance ever becomes intentional.

## The market/account facade — decoupling from Binance
`providers/market_api.py` is the facade that routes by **symbol** to the providers (the goal:
the trade monitor becomes generic, not Binance-only).
- The `MarketDataProvider` interface: `get_current_price`, `get_price_history`, `free_balance(asset)`,
  `get_orders(symbol, side, since)`, `get_trades`, `open_orders`,
  `place_order(symbol, side, price, qty, **kwargs)`.
- Providers: `BinanceProvider`, `HyperliquidProvider`, `kraken_provider`, `t212_provider`.
- `MarketApi([providers])` picks the first provider whose `supports_symbol(symbol)` matches; if none
  claims it, the **default is the first, Binance** (behaviour-preserving). The `api` singleton.
- `monitortrades` uses the facade for price, trend, balance, orders and `place_order`. Binance
  stays identical (BinanceProvider delegates to `bapi`/`bapi_placeorder`).
- A generic Instrument plus `instruments.conf` (resolved through `provider_by_name`); BTC/TAO on Binance unchanged.

## The spot DCA/trailing engine

`strategies/spot_dca.py` holds the base v2 financial decision and depends only on
`StrategyExecutor`. Kraken injects `KrakenProvider`, and the replay injects the offline
executor; both run the same class. `kraken/strategy.py` remains a shim for the historical
commands. The state directory, the notifier and the venue label are injectable, but the
Kraken fallback keeps exactly the existing state file.

`hl_bot.py` injects `HyperliquidProvider` into the same `spot_dca` engine.
T212, the legacy PERP engine and delta-neutral are not aliases of it: providers may
satisfy the same mechanical contract, but distinct financial strategies stay separate.

`strategies/state_store.py` centralises the financial snapshots for the spot engine and
T212. Writing is atomic (`fsync` followed by `os.replace`); in real mode, corrupt or
unsaveable state stops the decisions, while PAPER may start clean.

The T212 engine keeps an order locally until the venue reports a terminal status,
including after a cancellation request has been accepted. If the cancellation fails or is
still in flight, it places no repricing or TP ladder on top of the possibly active order;
STOP/trailing may send the urgent exit once the cancellations are accepted, but both
orders stay reconciled.

The T212 engine uses `T212Provider` for the whole submit/status/cancel cycle, while
keeping its own financial rules and the Yahoo feed. The position quantity stays anchored
in the portfolio, and price and P&L come from the real cumulative fills only when the
order delta matches the portfolio delta. Partial fills are applied once; if the status is
temporarily unavailable, the order stays tracked. STOP and trailing are MARKET orders; the
replay fills them at the next bar's open and may apply adverse spread and slippage.

`providers/execution_audit.py` is a strictly observational decorator over
`StrategyExecutor`. Every live intent gets an `intent_id`, kept in the order state, and
submit/status/cancel are written as JSONL into `logger/execution_audit/`.
A failure of the audit can neither refuse nor modify an order.

### HYPE on Hyperliquid (SPOT)
`providers/hyperliquid_provider.py`:
- **public** HL price/history (the @index pair, e.g. `@107` = HYPE/USDC);
- `free_balance` is SPOT (`total − hold`); `get_orders`/`get_trades` are SPOT fills
  (`coin == @index`; PERP fills with `coin=HYPE` are EXCLUDED, so DN does not get mixed in);
- it reuses `hyperliquid/hl_client.py` (the SDK) with a **LAZY import** — the fleet does NOT fall over
  if the HL SDK is missing from its venv (Binance unaffected).
- **Separate gates:** `MT_HYPE_ENABLED` claims HYPE in `monitortrades`, while
  `HL_LIVE_ORDERS` lets the provider send orders. The values can be overridden by
  `.env`; the real state is established from the manifest plus the processes plus the
  environment, not from `config.env` alone.
- At the audit of 21 August 2026, the `PAPER-1` incident from the legacy Kraken fallback
  was fixed: the launcher isolates the HL state and separates PAPER from LIVE.
  The process is now stopped and absent from the manifest; the scaled 1,000/600 profile
  can deploy up to 7,000 USDC, above the ~1,024 USDC available balance.
- ⚠ **Spot co-mingling** (see [OPERATIONS.md](OPERATIONS.md) §3): if DN or several owners
  are reactivated, the same HYPE spot balance can be sold by the wrong engine.

## Multi-process Kraken (unified in cacheManager)
For 2-3 HYPE trading processes on Kraken (the same `HYPEUSD` symbol) on ONE account:
- **`cacheManager.py`** (`_KrakenAccountTradeBridge` in `cacheaccount.py`) runs an isolated background thread
  that keeps the fills in a cache with its own NAMESPACE
  (`cachedb/trades/cache_trade_kraken.json`); `kraken_provider.get_orders` READS from it (a correct
  cross-process profit guard plus a single feed, so the rate limit is fine), falling back to
  `TradesHistory`.
  - **poll** mode (default, ~5s) / **ws** mode (`KRAKEN_CACHE_MODE=ws`, real-time `ownTrades` —
    the code is ready but inactive; for scalping under 5s it needs `websocket-client`).
- **The Kraken nonce is per KEY** and strictly increasing, so each process needs its own key
  pair (`KRAKEN_API_KEY` / `_WS`), otherwise "Invalid nonce". The keys live ONLY in `kraken/.env*`.
- **Balance:** one account means every process sees the same `free_balance` (a risk of over-selling
  the same symbol); mitigated by the weight cap, the cooldown and the exchange's own rejection.
  Extra, only if needed: a balance reservation layer in the shared cache.

## Trailing stop (unified multi-venue module over a shared core)
A CRASH breaker on the manual holdings (NOT alpha): a WIDE threshold (Binance 20-22%, Kraken 15-25%, Hyperliquid 24%)
fires only on a sustained collapse. The shared state machine lives in `trailing_core.py`, and the
three venue adapters (`TrailingStop`, `KrakenTrailing`, `HyperliquidTrailing`) are consolidated
into the single root module `trailing_stop.py`.
- **`trailing_core.py`** is the venue-agnostic core: `TrailingCore` (warmup -> track the peak ->
  sell at -trail% -> re-buy on a bounce from the low), `TrailingAdapterBase`,
  `StrategyExecutorTrailingAdapter`, and `MultiVenueTrailingRunner`.
- **`trailing_stop.py`** hosts the three concrete venue adapters registered in `VENUE_ADAPTER_REGISTRY`
  and runs either all venues in one daemon (`--venue all`, the default in `procs.conf`, heartbeat
  `trailing_stop`) or any selected subset (`--venue binance|kraken|hyperliquid`), with isolated
  per-venue config (`*/trailing_stop.conf`) and state files (`statedb/bots/trailing_state_<venue>.json`).
- **The adapter contract** (duck-typed): `assets()->(key,asset,pair,trail)`, `begin_tick()->bool`,
  `free_qty(asset)`, `price(pair)`, `trend(pair)`, `execute_sell(...)`, `execute_rebuy(...)`,
  plus `log_*` (venue-specific wording). A new provider only implements a leaf subclass and registry
  entry; the decision logic is never rewritten.
- **The state machine** (`_process`, per asset per tick): (1) **warmup** if `min_profit_pct>0` (it does
  not arm until `price>=entry*(1+min%)`, which avoids selling at a loss after a dip right after you
  bought); (2) a pending **re-buy** (a `+bounce%` recovery from the low, skipped if the trend is
  clearly down); (3) below notional -> skip; (4) `price>peak` -> raise the peak;
  (5) `price<=peak*(1-trail%)` -> sell `free*sell_fraction`, re-arm the peak and arm the `rebuy`.
- **Persisted state** (the schema is unchanged by the refactor): `{"<key>": {"peak", "rebuy":{qty,sell_price,low}?, "warmup_at"?}}`.
  Per-venue trailing state is stored symmetrically at `statedb/bots/trailing_state_<venue>.json` (Binance keyed by symbol; Kraken and Hyperliquid keyed by base asset via the shared `StrategyExecutorTrailingAdapter`).
  It survives a restart (the peak is not reset).
- **`item_isolation`** (the error model, a genuine difference): Binance `True` = a try per coin plus
  always saving; Kraken/Hyperliquid `False` = one try for the whole tick, with no save on error.
- **Config**: `*/trailing_stop.conf` -- `(KRAKEN_|HL_)TRAILING_ENABLED` means LIVE (dry run by default), `_REBUY_*`,
  `_MIN_PROFIT_PCT`; per-instrument membership and thresholds live in `instruments.conf` (`role.trailing=yes`).
  **Notification**: Kraken and Hyperliquid call `notify()` (ntfy plus email, `source=<venue>-trail`) on fills;
  Binance logs only (confirm through the state file or `python3 trailing_stop.py --status`).
- **Tests**: `tests/test_trailing_stop.py`, `tests/test_trailing_kraken.py`, `tests/test_trailing_hyperliquid.py`.
  CLI: `--venue all|binance|kraken|hyperliquid`, `--once`, `--status` (read-only, no live keys required).
  Launched from `procs.conf` (`trailing_stop.py --venue all`) and supervised by `healthcheck.sh --supervise`
  (see [OPERATIONS.md](OPERATIONS.md)).

## Market Intelligence Architecture
The `intelligence/` framework provides a four-pillar decision and capital protection layer:
1. **Internal Quantitative**: Kalman trend state, linear gradients, mean reversion, and mathematical guards (anti-FOMO parabolic surge guard, Weibull trend exhaustion guard downscaling mature moves past P90, noise floor guard).
2. **External Microstructure**: Whale flow volume prints, orderbook depth imbalance, liquidation cascade vetoes, **Whale Taker Flow Supremacy**, and an 8-regime divergence classifier correlating $\Delta P_{1h}$, $\Delta OI_{1h}$, taker buy/sell ratios, and funding rates (detecting trapped shorts in `short_squeeze_primed`, explosive buying in `short_squeeze`, and distinguishing forced `long_liquidation` from orderly `long_unwinding`).
3. **Sentiment & LLM Reasoning**: Fear & Greed contrarian triggers, market breadth, and Google Gemini LLM reasoning (periodic macro assessments and pre-flight risk vetting on orders >= 400 EUR).
4. **Macro Geopolitical Shield**: Real-time Google News RSS screening with Gemini risk scoring to veto BUYs during international conflict or energy supply shocks.

Wired into `order_guard.py` via `check_intelligence_guards()` and configured in `order_guard.conf`. For complete specifications and backtest verification evidence, see [MARKET_INTELLIGENCE.md](MARKET_INTELLIGENCE.md).

## Performance Optimizations and Non-blocking Execution

To maintain sub-millisecond execution loops across high-frequency price analysis and placement guards, the runtime avoids repetitive allocations, heavy Python wrappers, and in-band network calls:

1. **Analytical Closed-Form OLS Regressions (`pricewindow.py`, `priceAnalysis.py`, `hyperliquid/price_analysis.py`)**:
   - Replaced general-purpose library routines (`scipy.stats.linregress` and `numpy.polyfit(..., 1)`) with vectorized, closed-form formulas:
     \[
     \text{slope} = \frac{N \sum xy - \sum x \sum y}{N \sum x^2 - (\sum x)^2}, \quad r = \frac{N \sum xy - \sum x \sum y}{\sqrt{[N \sum x^2 - (\sum x)^2][N \sum y^2 - (\sum y)^2]}}
     \]
   - Evaluates directly in C-speed vector arithmetic. Bit-for-bit numerical parity confirmed against `linregress` across 30,000 randomized test trials ($\Delta < 10^{-11}$).
2. **Dirty-Flag Position Cost Basis Memoization (`monitortrades.py`)**:
   - Instead of recalculating unmemoized cumulative position statistics on every tick, `_pos_stats_cache_by_symbol` caches the result and invalidates strictly on order placements, cancellations, or a 15-second heartbeat timeout.
3. **Analytical Single-Ratio Return Volatility (`intelligence/internal/state/volatility.py`)**:
   - Uses single logarithmic division rather than computing and allocating full difference arrays, achieving zero discrepancy ($0.00\text{e}+00$) with baseline array slicing.
   - Provides canonical SSOT for volatility ratio and percentage resolution across `PositionExitManager`, `monitortrades`, and `spot_engine`.
4. **Zero-Latency Non-blocking Snapshot Policy (`allow_network=False`)**:
   - `order_guard.py` evaluates external Pillar 2 (orderbook depth, whale flow, funding rates) and Pillar 4 (geopolitical threat state) guards strictly from in-memory structures or cached local JSON snapshots.
   - Network polling is decoupled into background collectors. If snapshot data is absent, guards fail open safely without blocking order placement.
5. **Single-Placement Intelligence Memoization**:
   - `regime_context._intelligence_decision` caches the evaluated decision for the lifespan of an `Instrument.place` invocation, preventing repeated execution of guards across multiple internal checks.

## Unified Cross-Venue Trade Weight and Quantity Policy (`order_guard.py`)

A centralized, platform-agnostic allocation and quantity-limiting layer evaluated before placing orders across all venues (Binance, Kraken, Hyperliquid):

1. **Canonical Weight Resolution (`resolve_trade_weight`)**:
   - **Tier 1 (Own Trend Gaussian)**: When a coin has a verified long-term trend, reads `priceAnalysis.get_weight_for_cash_permission_at_quant_time` (evaluating Gaussian distribution, Lindy plateau, and 3-zone momentum/exhaustion bounds).
   - **Tier 2 (Cross-Venue Proxy)**: When the symbol has no trend of its own (e.g. `TAOUSDC` or `HYPE` during consolidation or new listings), looks up `<venue>_weight_proxy` (configured to `BTCUSDC` in `order_guard.conf`). If the proxy has an active trend, applies the proxy's Gaussian weight.
   - **Tier 3 (Conservative Chop Fallback)**: If neither the symbol nor proxy has an active trend, falls back to `get_chop_weight_cfg(provider_name)` (default `0.03` / 3%).
   - **Fault-Isolation**: Infrastructure downtime (exceptions from `priceAnalysis`) causes BUY submissions to fail closed with `SubmissionRefused("weight_policy_unavailable")`, while SELL orders fail open to balance cap to preserve exit liquidity. Corrupt numeric outputs (NaN or out-of-range weights) raise `invalid_weight_policy_weight`.

2. **Unified Mathematical Quantity Capping (`compute_weight_capped_qty`)**:
   - Enforces 24-hour traded value limits identically across Binance (`bapi_placeorder.apply_weight_limit`) and shared venues (`order_guard.weight_limit`):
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
   - Eliminates duplicate logic between venue drivers and unifies behavior across the fleet.

## Single Source of Truth for Sizing, Pricing, and Precision (`providers/quantity.py`, `providers/base.py`)

A unified, venue-agnostic execution contract eliminates duplicated formatting and rounding code across individual strategy callers:

1. **Venue Precision Abstraction (`PairPrecision`)**:
   - Encapsulated in the immutable `PairPrecision` dataclass (`price_decimals`, `volume_decimals`, `order_min`, `base_asset`).
   - Every provider implements `pair_precision(symbol)` and standard rounding helpers:
     - `round_quantity(symbol, qty)`: floors quantity to the venue's step/lot size, guaranteeing the order never breaches available account balance.
     - `round_price(symbol, price)`: rounds limit price to the venue's tick size/price decimals, preventing exchange tick-rejection errors.
     - `order_filter_refusal(symbol, side, price, qty)`: preflights minimum order size and notional limits before order dispatch.
     - `min_order_qty(symbol)`: returns minimum allowable order quantity.
   - Delegated transparently by the top-level `MarketApi` facade (`market_api.round_quantity`, `market_api.round_price`).

2. **Autonomous Quantity Decision Flow (`qty=None` Contract)**:
   - Callers/strategies simply declare their trading intent (`side="BUY"` / `"SELL"`), optionally specifying a target or limit price, leaving `qty=None`.
   - `Instrument.place` passes `qty=None` into `decide_quantity(...)`, where `requested` defaults to `+inf`:
     - **`balance_cap`**: reads available free balance from the venue (`quote` currency on BUY, `base` asset on SELL).
     - **`policy_cap`**: applies portfolio allocation and weight bounds.
     - **`fee_cap`**: reserves balance for exchange trading fees.
     - **Raw Sizing**: computes `min(balance_cap, policy_cap, fee_cap)`.
     - **Market Intelligence Scaling**: dynamically modulates BUY sizing via `intelligence.compute_combined_scale(regime_context)` (e.g., scaling down to 0.5x or 0.25x in adverse regime states).
     - **Precision Truncation**: rounds to venue decimal precision via `round_quantity`.
     - **Filter Guard**: validates lot size and notional constraints via `order_filter_refusal`.
   - If a caller supplies an explicit `qty`, it acts strictly as an upper bound (`requested`) and remains bounded by balance and risk guards.

3. **Automatic Price Tick Rounding in `Instrument.place`**:
   - All non-market (limit) orders pass automatically through `provider.round_price` before guards, order persistence, and venue submission. Callers never need manual `round(price, N)` calls.

4. **Order Retry Worker Quantity Synchronization**:
   - In flight intent claims are updated atomically with the downscaled, guard-adjusted quantity before submission, ensuring retries and outbox tracking never retain stale or un-scaled sizes.

## Single Source of Truth for Fleet Registry and Modular Monitoring

1. **Fleet Registry Architecture (`instruments.conf`)**:
   - `instruments.conf` is the solitary source of truth for instrument configuration across the fleet (Binance, Kraken, Hyperliquid, Trading212).
   - Defines symbols, asset pairs, market hours, isolation modes, operational roles (`role.mt`, `role.tradeall_fire`, `role.kalman_primary`, `role.trailing`, `role.assetguardian`, `role.archive`, `role.rtrade`), and per-coin parameters (trailing stop percentages, buy/max budgets).
   - Loaded and validated strictly via `instrument_registry.py` (`load_registry`, `select_instruments`, `symbols_for`, `single_symbol_for`).

2. **Lightweight Compatibility Facade (`symbols.py`)**:
   - `symbols.py` serves strictly as an import-light compatibility facade over `instrument_registry.py`, reading dynamically from `instruments.conf`.
   - Avoids pulling in heavy network clients or creating circular import chains across legacy callers.
   - Dynamic attribute resolution (`__getattr__`) maps any `<coin>symbol` dynamically against the registry.

3. **Active Modular Price Monitoring and State Ownership**:
   - Multi-source price aggregation, caching, and rate-limited polling are modularized in `market_monitor/pricefetcher.py`.
   - 24-hour spike/drop anomaly detection and alert cooldowns reside in `market_monitor/pricechecker.py`.
   - VExecutor (`vexecutor.py`) executes the patterns the pure `vsignal.py` identifies (fall and rise legs, V and inverted-V reversals; the reversals are logged only): it rests one deep BUY after a sharp fall on instruments carrying `vexecutor.fall_usd` and places one BUY near the market after a sharp rise on instruments carrying `vexecutor.rise_usd` (owner `vexecutor_rise`: active execution policy, profit gate off in `order_guard.conf`, cancelled after `VX_RISE_VALIDITY_MIN`); thresholds derive from one per-instrument anchor (`vexecutor.fall_pct` per `VX_ANCHOR_WINDOW_MIN`, calibrated at about 6x the long-run hourly volatility and scaled by the square root of time), the bid depth scales with the observed fall, the bid is tracked in `vexecutor_state.json`, a refused attempt is retried under the same client order ID while the fall still triggers, and the deep bid sells its own fill: a SELL of the filled quantity rests at the price the fall started from (the reference of the triggered window) and is put back when something cancels it, and after `VX_EXIT_VALIDITY_HOURS` what is left is sold at the market (the exit skips the guards, `EXIT_BYPASS_GUARDS`; evidence in `offline/research/v_patterns/vx_exit_study.py`). The rise entry is left to the bots that exit in profit. Its BUYs skip `G_QLIMIT1` (`QUANTITY_POLICY_EXEMPT_BUY_BOTS`), `GI_WHALE`, `GLLM1`, and `GI_OBOOK` (`BYPASS_GUARDS` in `vexecutor.py`): the trend-weighted 24h budget is minimal exactly during a fall, the two flow guards veto the heavy-selling context where the bid tested best, and the order-book guard reads a band above the resting bid; like every resting limit BUY at least the profit margin under the price, it is exempt from `GT_S` inside `Instrument.place()` (`order_guard.is_resting_bid`, the rule `Instrument.probe_entry_gates` also uses); the hard cap is `vexecutor.budget_usd` per episode and at most `VX_MAX_FREE_CASH_RATIO` of the free quote balance. Its fills are its own to close: a by=AI stop-loss closes only lots the AI bought.
   - AssetGuardian position tracking and re-arm thresholds are managed exclusively by `AssetGuardianState` in `assetguardian.py`, persisted atomically with fail-closed concurrency locking in `cachedb/assetguardian_state.json`.

## Two-Tier In-Trade Exit Fortress & Fleet Protection Matrix

To guarantee capital preservation across spot, margin, and equity trading venues, MPTrade enforces a hardened **Two-Tier Exit Defense Framework** detailed in [`docs/FLEET_PROTECTION_MATRIX.md`](file:///home/predut/mptrade/docs/FLEET_PROTECTION_MATRIX.md):

```mermaid
flowchart TD
    subgraph Market ["Market Tick Stream"]
        TICK["Tick Ingestion & Mark-to-Market"]
    end

    subgraph Level1 ["Tier 1: Dynamic Pilot (Fine-Tuning Execution)"]
        direction TB
        TICK --> PEM["PositionExitManager\n(strategies/position_exit_manager.py)"]
        PEM --> MDHTP["MDHTP (Multi-Horizon Dynamic Take Profit)\n• Trend-Riding Deferral on Uptrend\n• Guaranteed Profit Floor (min locked gain)\n• Dynamic Micro-Trailing (k=1.5 x vol_1h)\n• Stagnation Timeout (18m / 1080s)\n• Trend Reversal Market Exit"]
        PEM --> MHDSL["MHDSL (Multi-Horizon Dynamic Stop Loss)\n• Priority 1: Hard Disaster Floor (vol-scaled, capped 15%)\n• Monotonic Ratchet (Floor never loosens)\n• Priority 2: Bounce Watch Deferral (<=220s)\n• Priority 2A: Structural Support Breakout\n• Priority 2B: Bounce Rollover Ratchet\n• Priority 3: Smart SL Controller (Whale Wall)"]
        PEM --> MHDRE["MHDRE (Symmetrical Re-Entry Mirror)\n• Post-STOP: Confirmed trough bounce + ratchet\n• Post-TP: Bull pullback or range discount"]
    end

    subgraph Level2 ["Tier 2: Extreme Airbag (Crash Circuit Breaker)"]
        direction TB
        TICK --> CORE["TrailingCore State Machine\n(trailing_core.py)"]
        CORE --> CB["Crash Circuit Breaker\n• Decoupled from profit warmup\n• Wide collapse trigger (-8% to -26%)\n• unlock_qty: Cancels resting sell limits\n• target_exit_qty: Accumulates partial fills\n• Force market execution (force=True)\n• Guard bypass for emergency exits"]
    end

    Level1 -->|Orderly Exit| DISPATCH["🚀 Order Dispatch Engine"]
    Level2 -->|Emergency Breaker| DISPATCH
```

### Key Safety Invariants & Execution Guarantees
1. **DCA Buy Suppression on Bounce Watch (`sl_bounce_state`):**
   - Across Kraken & Hyperliquid (`spot_engine.py`) and Trading 212 (`strategy.py`), when a position breaches stop-loss territory and enters bounce deferral, placing new DCA buy orders is **strictly suppressed** to avoid capital dilution into an unconfirmed breakdown.
2. **Automatic Balance Unlocking (`unlock_qty`):**
   - Prevents emergency liquidations from failing due to balances locked in passive resting TP limit orders. Adapters query open orders and cancel conflicting sell limits before executing market stops.
3. **Partial Exit Tracking (`target_exit_qty`):**
   - `TrailingCore` accumulates sold quantities and cost basis across partial fills, preserving peak protection and armed rebuy sizing until the entire target position is cleared.
4. **Composite Client Order Identity (`client_order_id`):**
   - Orders embed strategy and bot lineage (`inst.client_order_id`), allowing `monitororder` to safely reprice and track orders without identity collisions.
5. **Exit Intent Persistence (`pending_exit` / `tp_pending_exit`):**
   - If an exit order is rejected by an exchange due to network blips or rate limits, the exit state does not revert to HOLD; it persists and re-executes until fill confirmation.
6. **Emergency Floor Under Cost Basis:**
   - If market price collapses below average cost basis during an active profit ride, an immediate emergency floor liquidation triggers, protecting original principal.
7. **Monitortrades STOP Rollback Protection:**
   - If stop-loss placement fails or is rejected, active TP orders are restored safely without race conditions.
8. **Disaster Buffer Capping (15% Cap) & Monotonic Ratchet:**
   - `sl_disaster_buffer_max_pct = 0.15` caps volatility-induced buffer expansion, preventing runaway stop-loss degradation during extreme spikes. Once armed, the disaster floor operates monotonically and never loosens upward in loss.
9. **Single Source of Truth for Volatility Resolution:**
   - `intelligence.internal.state.volatility` standardizes ratio vs percentage conversions across all exit engines, preventing scaling mismatches.





