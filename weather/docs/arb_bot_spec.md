# YES+NO Arbitrage Bot Spec

## Goal
Capture sub-second arbitrage moments when Polymarket's ask sum across both sides
of a binary market drops below $1 - fees. Forked from the existing C++ micro-
trader (`/opt/poly-arb/cpp/src/micro_trader_cpp.cpp`). Target initial asset: BTC.

## Performance envelope

Latency budget (total round-trip from arb-emerges to orders-filled):

| Stage | Target | Notes |
|-------|-------:|-------|
| WebSocket book event delivery | 10-50ms | Polymarket WS hosted in US-East |
| Book parse + arb detection | <1ms | C++ inline computation |
| Order construction + sign (×2 legs) | 20-50ms | EIP-712 sign on both sides |
| HTTP POST to CLOB (×2 legs, parallel) | 20-50ms | Warm keep-alive, parallel threads |
| **Total target** | **50-150ms** | |

Competitors (HFT arb bots, colocated) likely operate at 10-30ms. We are 3-10×
behind them but probably 5-10× faster than typical retail bots polling at 1-2s.

## Economic thresholds

Entry condition (all required):
```
up_ask + down_ask + fee(up_ask) + fee(down_ask) < 1.00 - MARGIN
where fee(p) = 0.072 * min(p, 1-p)
      MARGIN = 0.005  (buffer against fee estimation error & race loss)
```

Size per leg: start at 5 shares (minimum) on both legs. Scale later based on
observed fill rate and leg-failure frequency.

## Architecture

Three components inside a single binary:

1. **Market monitor** (single thread)
   - Polls Gamma API every 60s for current/next active BTC 5m market
   - When new market starts, signals the WS thread to resubscribe
   - Exits the process after market end to rotate (or handles gracefully)

2. **WebSocket listener** (thread A)
   - Connects to `wss://ws-subscriptions-clob.polymarket.com/ws/market`
   - Subscribes to both token IDs (`{"type":"Market","assets_ids":["up","down"]}`)
   - Parses each book/price_change message; maintains `BookState` with best bid/ask per side
   - On every book update: computes ask_sum, checks condition
   - When condition met: posts (market_ptr, up_ask, down_ask, shares) to the order thread queue

3. **Order placer** (thread B, pool of 1-2 workers)
   - Reads trigger from queue
   - Constructs TWO signed FAK orders (one BUY on UP, one BUY on DOWN)
   - Sends both HTTP POSTs in parallel (std::async or two threads)
   - Handles responses:
     - Both filled → done, log trade + open position
     - One filled, one rejected → **leg failure recovery** (see below)
     - Both rejected → log event, no action

## Leg failure recovery

If only one leg fills, we hold a one-sided position that we likely don't want.
Immediate recovery:

1. Within 500ms of first-leg fill, attempt to place a SELL FAK on the filled leg
   at best bid (market exit)
2. If SELL fills → small loss = bid-ask spread on that leg (~$0.01-0.03/share)
3. If SELL also fails → hold position to resolution (50/50 outcome, small expected
   loss)

Log every leg-failure event to understand actual failure rate vs our estimate.

## Safety rails

- **Max concurrent positions**: 1 (only fire when we have no open arb)
- **Max bets per hour**: 20 (catch runaway bugs)
- **Min wallet balance**: $10 (enough for 2-3 arbs including a bad leg-failure day)
- **Kill switch**: env var `ARB_BOT_ENABLED=0` causes clean exit at next safe point
- **Sanity check on every fire**: `ask_sum < 0.99` AND `min_size_both >= 5` AND
  `elapsed_since_last_book_update < 200ms` (otherwise the detection is stale)

## Logs

`/opt/polymarket-weather/arb_bot_log.csv`:
```
ts_ms, candle_ts, up_fill, dn_fill, up_shares, dn_shares,
up_order_id, dn_order_id, up_status, dn_status, leg_failure_type,
pnl_estimate, recovery_cost
```

`/opt/polymarket-weather/arb_bot_detections.csv` (fires + skips for observability):
```
ts_ms, up_ask, dn_ask, ask_sum, net_cents, fired, skip_reason
```

## Phases

### Phase 0 (done): WebSocket book data collection
- Passive `pm_book_ws_logger.py` running — gives us 24-48h of true book-update
  rates to confirm real arb opportunity count (vs our 2s-polling underestimate)

### Phase 1: Dry-run arb detection (C++ sim)
- Fork `micro_trader_cpp.cpp` → `arb_trader_cpp.cpp`
- Full WebSocket + detection logic, but DRY_RUN flag prevents actual order
  placement. Instead, logs what would have fired.
- Deploy for 24h alongside Phase 0 WS logger to see fire frequency.

### Phase 2: Live arb, tiny size
- Enable live orders at 5 shares per leg (minimum).
- Max 5 arb attempts per day, hard stop on 3 consecutive leg failures.
- Monitor: fill rate, leg-failure rate, realized PnL vs predicted.
- Run 3-5 days.

### Phase 3: Scale
- If Phase 2 shows positive real PnL and leg-failure rate < 30%, scale to 10-20
  shares per leg.
- Consider adding SOL/XRP markets if their WS data shows arb opportunities too
  (currently our 1.5h polled sample shows ~zero — need longer WS sample).

## Known risks

1. **Leg failure cascade**: if our OFF-by-200ms makes the second leg fill at
   worse price routinely, net EV could be negative despite "gross arb" detection.
2. **Fee surprise**: PM's actual fee formula may differ from our model.
   Phase 2 observations on realized fees will calibrate.
3. **Market rotation race**: mid-candle the market ID shifts; if our subscription
   lags we might arb on a market that's about to resolve, which is correct but
   tighter on time.
4. **Competing bots**: we may routinely be beaten to the arb by faster bots. If
   Phase 1 shows consistent "arb detected but would-have-missed" patterns, our
   ceiling is below theoretical.

## Open questions to answer before Phase 2

- What's the true arb rate from 24h of WS data? (Expected: 50-200/day on BTC.)
- How often does our "detection" lead to a profitable fire vs a race-loss?
  (Phase 1 dry-run answers this.)
- What's the realized fee on actual arb fills? (Phase 2 first few trades answer.)
- Does Polymarket penalize rapid-fire trades (rate limits, cooldowns)?
