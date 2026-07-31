# Exit Strategy: Forecast-Driven Position Management

## Overview

The weather arbitrage bot holds positions to market resolution (when the actual temperature is recorded). However, weather forecasts update every 6 hours and can shift significantly. This document defines when and how to exit positions early based on changing forecast data.

## Core Principle

**Hold when our information edge is positive. Sell when the market is paying more than our expected value.**

The exit decision is NOT based on arbitrary win probability thresholds. It's based on comparing our forecast-derived win probability against the current market bid price for our side. This is the same edge calculation used for entry, applied in reverse.

```
entry:  BUY  when  forecast_prob  >  market_price  +  min_edge
exit:   SELL when  forecast_prob  <  market_bid    -  exit_buffer
```

## Edge Calculation

For any open position:

```
our_win_prob = probability our side (YES or NO) resolves to $1.00
market_bid   = current best bid price for the token we hold
current_edge = our_win_prob - market_bid
```

### Computing `our_win_prob`

For a YES position on bucket [lo, hi]:
```
our_win_prob = count(ensemble members with daily_high in [lo, hi]) / total_members
```

For a NO position on bucket [lo, hi]:
```
our_win_prob = 1 - count(ensemble members with daily_high in [lo, hi]) / total_members
```

The daily high per ensemble member is the maximum temperature across all hours of the target date for that member. This matches how wunderground.com reports the "highest temperature" for resolution.

### Computing `market_bid`

The market bid is fetched from the Polymarket CLOB order book for the token ID we hold. This is what we'd actually receive if we sold right now.

If no bid exists (empty book), we cannot exit and must hold to resolution.

## Exit Rules

### Rule 1: Negative Edge Exit (Forced)

```
IF current_edge < -5%:
   → SELL immediately at market bid
```

**Rationale:** The forecast has flipped against us. The market is paying more than our expected value. Every minute we hold, we're making a negative EV bet. Exit regardless of profit/loss.

**Example:**
- We hold London 14°C NO at $0.72 cost
- New forecast: 10/30 members predict exactly 14°C → our_win_prob = 67%
- Market bid for our NO token: $0.80
- Edge = 67% - 80% = **-13%** → SELL at $0.80
- Result: $0.80 - $0.72 = +$0.08/share profit (lucky exit)

### Rule 2: Thin Edge Profit-Take

```
IF current_edge < +3% AND current_bid > entry_price:
   → SELL to lock in profit
```

**Rationale:** The edge has narrowed to the point where a single forecast update could flip it negative. If we're profitable, take the money rather than risk the next 6-hourly model run wiping out our edge.

**Example:**
- We hold Miami 80-81°F YES at $0.10 cost
- Forecast: 18/30 members in range → our_win_prob = 60%
- Market bid: $0.58
- Edge = 60% - 58% = **+2%** → thin edge, but bid ($0.58) > cost ($0.10)
- SELL at $0.58 → lock in $0.48/share profit

### Rule 3: Hold with Edge

```
IF current_edge > +5%:
   → HOLD position
```

**Rationale:** We still have meaningful information advantage over the market. The forecast supports our position more strongly than the market price reflects. Continue holding to resolution.

**Example:**
- We hold Shanghai 12°C NO at $0.54 cost
- Forecast: 0/30 members at 12°C → our_win_prob = 100%
- Market bid: $0.85
- Edge = 100% - 85% = **+15%** → strong edge, HOLD
- Expected resolution payout: $1.00 vs selling at $0.85

### Rule 4: Dead Zone (3-5% edge)

```
IF current_edge is between +3% and +5%:
   → HOLD but flag for close monitoring
   → Check every scan (5 minutes) instead of waiting for next cycle
```

**Rationale:** Edge is positive but fragile. One forecast shift could push it below 3% or negative. Don't sell yet (still +EV to hold), but be ready to act.

## When NOT to Exit

1. **No bid on the book.** If the CLOB has no bids for our token, we can't sell. Hold to resolution.

2. **Within 2 hours of resolution.** If the market resolves in <2 hours, the forecast is maximally accurate and unlikely to shift. Hold unless edge is deeply negative (<-15%).

3. **Sell price below $0.01.** Transaction not worth the gas/effort. Hold and accept the loss.

## Forecast Update Schedule

GFS ensemble model runs are issued 4x daily and become available ~3.5 hours after the run starts:

| Model Run | Available (approx) | Best For |
|-----------|-------------------|----------|
| 00z | 03:30 UTC | Tomorrow's forecasts |
| 06z | 09:30 UTC | Same-day forecasts |
| 12z | 15:30 UTC | Same-day/tomorrow |
| 18z | 21:30 UTC | Tomorrow's forecasts |

**Key risk windows:** Positions are most vulnerable to forecast shifts right after a new model run becomes available. The bot should do a position health check immediately after each model update time.

## Worked Example: Full Lifecycle

### Entry
- **09:42 UTC Mar 15** — Bot scans markets
- London Mar 17 forecast: mean 10.5°C, 0/30 at 14°C
- Market: 14°C NO priced at $0.72
- Edge = 100% - 72% = **+28%** → BUY 6 shares at $0.72 ($4.32)

### Hold Through Forecast Updates
- **15:30 UTC Mar 15** (12z update) — mean shifts to 12.1°C, 0/30 at 14°C
  - Edge = 100% - 78% = +22% → HOLD
- **21:30 UTC Mar 15** (18z update) — mean shifts to 13.5°C, 1/30 at 14°C
  - Edge = 97% - 82% = +15% → HOLD
- **03:30 UTC Mar 16** (00z update) — mean shifts to 13.8°C, 5/30 at 14°C
  - Edge = 83% - 80% = +3% → THIN EDGE, bid $0.80 > cost $0.72 → **SELL**
  - Locked in profit: $0.80 - $0.72 = +$0.48

### Alternative: Hold to Resolution
- If we didn't sell, and the actual high was 14°C → NO loses → **-$4.32**
- If actual high was 13°C → NO wins → **+$1.68** ($6.00 - $4.32)

### The Exit Saved Us
By selling when edge thinned to +3%, we locked in $0.48 profit instead of risking a $4.32 loss. Even if we miss some upside (the $1.68 from holding to a correct resolution), the risk-adjusted return of exiting early is better.

## Expected Value Math

For any position, EV of holding vs selling:

```
EV(hold) = win_prob × $1.00 + (1 - win_prob) × $0.00 = win_prob
EV(sell) = market_bid

HOLD when: EV(hold) > EV(sell)  →  win_prob > market_bid
SELL when: EV(hold) < EV(sell)  →  win_prob < market_bid
```

The 3% and 5% buffers exist to avoid excessive trading from noise:
- We don't sell the instant edge goes to 0% (might bounce back next scan)
- We require edge to drop to -5% before forced exit (confirmed flip, not noise)
- We profit-take at +3% only if we're already in profit (asymmetric — protect gains)

## Risks and Limitations

### Model Risk
The ensemble forecast IS our edge. If the model is systematically biased for a city (e.g., always predicts London 1°C too warm), our probabilities are wrong. Mitigation: the bot uses the GFS ensemble mean, which has well-studied biases that are generally <1°C for 24-48hr forecasts.

### Liquidity Risk
Weather markets on Polymarket can have thin order books. The bid might be far below fair value, or there might be no bid at all. In these cases, selling at a bad price is worse than holding. The exit logic should only sell at reasonable prices (bid > $0.01, spread < 20%).

### Whipsaw Risk
Forecasts can oscillate between model runs. Mean might go 12°C → 14°C → 12.5°C. Without buffers, we'd sell at 14°C and miss the reversion. The 3-5% buffer zones prevent this.

### Resolution Timing
Wunderground may not finalize temperature data immediately at midnight. There can be a 6-12 hour delay before the market resolves. During this window, the outcome is known (weather stations report real-time) but the market hasn't settled. This is an opportunity, not a risk — if the actual temp is already recorded and confirms our position, hold.

## Implementation Notes

The exit check runs every scan cycle (5 minutes by default). For each open position:

1. Fetch latest ensemble forecast for the position's city and target date
2. Compute daily high per member for the target date
3. Calculate `our_win_prob` based on how many members fall in the bucket
4. Fetch current market bid for our token from CLOB order book
5. Compute `current_edge = our_win_prob - market_bid`
6. Apply exit rules (negative edge → sell, thin edge + profitable → sell, else hold)
7. If selling, place a FOK sell order at the bid price
8. Log the exit with full context (edge, probability, bid, P&L)

## Backtesting Considerations

To validate this strategy, a backtest should:

1. **Replay historical ensemble forecasts** — not just the final forecast, but each 6-hourly update leading up to resolution
2. **Simulate market prices** — use historical Polymarket price data if available, or model prices as lagging the forecast probability by some amount
3. **Compare hold-to-resolution vs edge-based-exit** across many markets
4. **Measure:**
   - Total P&L with exits vs hold-only
   - Win rate with exits vs hold-only
   - Maximum drawdown with exits vs hold-only
   - Sharpe ratio
5. **Sensitivity test the buffer thresholds** — try (0%, 0%), (3%, 5%), (5%, 10%) and compare
6. **Account for liquidity** — if historical book depth is unavailable, assume we can exit at mid-price minus 2% slippage
