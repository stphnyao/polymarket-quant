# Execution latency on Polymarket

Measured order round-trip: **22 ms median, 55 ms p99** on the tighter sample.
Roughly four times better than the design budget. It made almost no difference
to profitability, and that turns out to be the more interesting result.

## What was measured

The timer wraps order placement in the Rust client:

```rust
let t0 = Instant::now();
match client.post_order(..., OrderSide::Buy, OrderType::Gtc, false, market.fee_rate).await {
    Ok(resp) => {
        let ms = t0.elapsed().as_millis();
```

So `latency_ms` covers order struct construction, EIP-712 signing, the HTTPS
POST to the CLOB, and the acknowledgement. It excludes WebSocket book delivery
and the decision itself.

Percentiles from two production logs:

| Log | n | min | p50 | p90 | p99 | max | mean |
|---|--:|--:|--:|--:|--:|--:|--:|
| `postres_sweep` | 80 | 17 | **22** | 30 | 55 | 55 | 24 |
| `penny_log` | 208 | 15 | **22** | 53 | 956 | 1490 | 53 |

All values in milliseconds, from a VPS in Europe against Polymarket's US-East
infrastructure.

## Against the design budget

The [arb bot spec](../weather/docs/arb_bot_spec.md) budgeted:

| Stage | Target |
|---|--:|
| WebSocket book event delivery | 10–50 ms |
| Book parse + arb detection | <1 ms |
| Order construction + sign (×2 legs) | 20–50 ms |
| HTTP POST to CLOB (×2 legs, parallel) | 20–50 ms |
| **Total** | **50–150 ms** |

The measured span corresponds to rows 3 and 4 — budgeted at 40–100 ms combined,
measured at 22 ms median. EIP-712 signing in Rust is cheap enough to vanish into
the network round-trip, and keep-alive connections do most of the rest.

## The p99 nobody chased

`penny_log` has a 956 ms p99 against a 22 ms median — a 43× spread. `postres_sweep`
does not, topping out at 55 ms.

The difference is almost certainly connection reuse: `postres_sweep` fires a
tight burst over a warm connection, while `penny_log` spans long idle gaps where
the pool goes cold and some orders eat a fresh TLS handshake. That is a
hypothesis, not a diagnosis — it was never instrumented, because by the time
anyone looked at the tail it was clear latency was not the binding constraint.

Worth stating plainly: if you are actually racing for fills, the p99 is the
number that matters, not the median. A strategy losing 1% of its orders to a
one-second stall is losing exactly the orders that were worth winning.

## Why it did not matter

The strategies here fall into two groups, and neither was latency-bound.

**The sports models** (tennis, MLB, esports) trade on pre-match predictions
minutes to hours before the event. Their gate is a 5–60 minute pre-tip window.
A 22 ms round-trip versus a 500 ms one is invisible at that resolution — the
edge, where it exists, comes from the model, and
[no amount of speed rescues a model without one](03-clv-not-roi.md).

**The crypto price-bin strategies** are latency-sensitive in principle. But the
spec's own assessment is the honest one: colocated HFT arbitrage operates at
10–30 ms total round-trip including book delivery. A European VPS at 22 ms for
the order leg alone, plus 10–50 ms for WebSocket delivery, is not competitive
for genuine arbitrage. It is fast enough to beat retail bots polling at 1–2 s
intervals, and that is the actual niche.

The real ceiling is geographic. Order-leg latency was optimised to about a
quarter of budget; the remaining cost is distance to US-East, and no amount of
Rust fixes that. Moving the host would buy more than any further code
optimisation.

## What was worth doing

**Rust for the signing path.** EIP-712 signing plus order construction disappears
into the noise floor. There is a Python implementation of the same path in this
repo, and a parity test asserting the two produce identical signing hashes —
which is the useful pattern: prototype in Python, port the hot path, then test
that they agree byte for byte.

**Keep-alive and parallel legs.** Two-legged arbitrage posting sequentially
doubles exposure to leg-failure risk. Parallel POSTs over warm connections was
the single highest-leverage change.

**Measuring at all.** The `latency_ms` column costs one `Instant::now()` and made
it possible to state a number here instead of an impression. Most of what is
claimed about trading-system speed is unmeasured, and the measurement is nearly
free.

## What was not

Optimising a 22 ms median down to 15 ms, when book delivery is 10–50 ms, the
competition is colocated, and the strategies with actual edge operate on
minute-scale windows.

The order of operations should have been: establish the edge, determine whether
latency binds, then optimise. It went the other way around, which is a pleasant
way to spend a weekend and not a way to make money.
