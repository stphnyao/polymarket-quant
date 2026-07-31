# Findings: @countryside — NBA strategy reverse-engineering

Wallet: `0xbddf61af533ff524d27154e589d2d7a81510c684`
Portfolio MTM: ~$1.7M
Sample window: 2025-11-18 → 2026-05-01 (~6 months / 165 days)
Total NBA fills: 426  •  NBA volume: $7.0M  •  Distinct NBA games touched: 187

> Numbers reproduced by `notebooks/02_countryside_nba.ipynb` from cached data
> in `data/`. Re-run top-to-bottom for a fresh slice.

---

## TL;DR

**They are a positive-CLV NBA lineup-news trader running a watchlist.** The
edge is small per fill (~1¢ probability points) but statistically robust
(t≈6.7, p≈1e-10 across 367 pre-game fills). It concentrates in the
15-50 minutes before tip-off — exactly the post-inactive-list window —
and lives in the 35-55¢ entry-price band. They touch only ~1 in 6 NBA
games and skip ~4 in 10 game-nights entirely. Realized PnL on this
sample is roughly flat (+$84k on $7M settled), but that's variance
around a positive-EV process, not a sign of no edge.

---

## 1. Volume & shape

- 78% of fills, 85% of volume in NBA. Other 22% mostly FIFA WC longshot YES legs.
- Bet types (settled NBA legs): 154 moneyline, 117 spread, 5 finals longshots
- Almost never sells: only 8 of 278 NBA legs have any SELL fills. Buy-and-ride-to-resolution.
- 33% of legs are multi-fill BUYs (median 16 min between adds).
  - **Press up, don't average down**: 49 of 91 multi-fill legs add at *higher* prices; only 5 average down.
- ML + spread same-team correlation = **100%** on the 44 games where both are taken (no hedging — doubled exposure).

## 2. Selection — they are highly selective

| Metric | Value |
|---|---:|
| NBA games in window (universe) | 1,083 |
| Games touched | **187 (17%)** |
| Game-days in window | 154 |
| Days they fired ≥1 bet | 90 (58%) |
| Days completely skipped | **64 (42%)** |
| On active days, share of slate touched (median) | **25%** |
| Games per active day (mean) | 1-2 |

Throughput is roughly constant (1-2 games per active day) across slate
sizes 1-15 — consistent with a hand-curated watchlist process, not a
model that scores every game.

### Selection signature

**Teams (lift vs base rate, lift > 1.2 = over-picked):**
- Heavy over: Lakers (1.64×), Raptors (1.49×), Pistons (1.49×), Warriors (1.41×), Nuggets (1.39×), Suns (1.30×)
- Heavy avoid: Mavs (0.52×), Clippers (0.58×), Jazz (0.59×), Kings (0.60×), Wizards (0.66×)
- Two clusters in the over-picked group:
  - Star-driven contenders (LAL, GSW, DEN, PHX) — single-player news shifts the line
  - Young/role-player teams (TOR, DET, MEM, ORL) — frequent rotation news under-priced by the rest of the market

**Spread magnitude:**
- Sweet spot: **3-6 point spreads** (33% of touched vs 23% of universe, lift 1.46)
- Avoided: **9-12 point stretchy favorites** (7% vs 17%, lift 0.42)
- Mechanistic fit: a star sitting moves a 4-point line ~5 points, swinging implied prob by 15-20% on the close side — exactly the CLV they capture. On 10-point spreads the same news swings probability by only 5-8%.

**Day of week:**
| Day | Lift |
|---|---:|
| Fri | 1.28× |
| Thu | 1.21× |
| Wed | 1.04× |
| Sat | 0.95× |
| Sun | 0.90× |
| Mon | 0.83× |
| Tue | **0.72×** |

### One-sentence selection rule

> Competitive games (3-6 point spread) featuring star-driven contenders
> (Lakers / Warriors / Nuggets / Suns) or news-prone role-player teams
> (Raptors / Pistons / Grizzlies / Magic), preferring Thursday/Friday
> slates and skipping quiet-roster franchises.

## 3. Timing — when on the clock do they fire?

- 90% of fills are pre-game; 10% in the first 30 min after listed tip
- Median fill is 92 min before tip; bimodal cluster (1-24h cluster + 5-60m cluster)
- Wall-clock peak: 4-9pm ET (NBA pre-game window), 7pm ET highest fill count

### CLV decay curve at 5-min resolution

| Min before tip | n | Mean CLV | % positive |
|---:|---:|---:|---:|
| 0-5m | 21 | −0.1¢ | **43%** ← edge gone |
| 5-10m | 11 | +0.2¢ | 64% |
| 10-15m | 23 | +0.3¢ | 65% |
| **15-20m** | 9 | +0.4¢ | 89% |
| **20-25m** | 11 | +0.9¢ | 91% |
| **25-30m** | 12 | +1.3¢ | 83% |
| **30-35m** | 5 | +0.9¢ | **100%** ← bullseye |
| **35-40m** | 10 | +1.5¢ | 90% |
| **40-45m** | 10 | +1.1¢ | 90% |
| **45-50m** | 9 | +0.9¢ | 89% |
| 50-55m | 9 | +0.6¢ | 67% |
| 55-60m | 4 | +2.1¢ | 75% |

Curve shape — sharp ramp at −50min, dead-flat plateau through 15-50min,
sharp cliff at −15min, *negative* by −5min — fits exactly with NBA's
official inactive-list publication at 30 minutes before tip-off.

## 4. Closing Line Value (CLV) — the strongest skill test

| Cut | n | Mean CLV | % positive | t-stat | p-value |
|---|---:|---:|---:|---:|---:|
| All pre-game fills | 367 | **+0.96¢** | 70% | +6.73 | **6.5e-11** |
| Moneyline | 235 | +0.84¢ | 63% | +4.56 | 8.4e-06 |
| Spread | 132 | **+1.17¢** | **82%** | +5.28 | 5.2e-07 |

Not luck. ~6σ result.

### Trajectory (cumulative $-CLV by month)

```
Nov 2025  +$4.5k
Dec       +$19.9k
Jan 2026  +$11.9k   (small drawdown)
Feb       +$19.7k
Mar       +$39.4k
Apr       +$77.4k   ← accelerating
May       +$80.2k   (partial)
```

Slope is growing, not decaying. Edge is intact and possibly widening.

### CLV by entry-price bucket — they're "fence-sitters"

Moneyline edge concentrates in **35-55¢ entries**:

| Bucket | n | Mean CLV | % pos | Hit rate |
|---|---:|---:|---:|---:|
| Longshot dog (0-20¢) | 22 | +0.7¢ | 55% | 23% |
| Dog (20-35¢) | 54 | +0.5¢ | 57% | 11% |
| **Mild dog (35-45¢)** | **63** | **+1.1¢** | **67%** | 37% |
| **Pickem (45-55¢)** | **39** | **+2.0¢** | **72%** | 54% |
| Mild fav (55-65¢) | 21 | +0.5¢ | 67% | 43% |
| **Fav (65-80¢)** | 18 | **−0.2¢** | 61% | 78% |
| Heavy fav (80-100¢) | 7 | +0.5¢ | 57% | 86% |

Edge is in the 35-55¢ band; clear favorites (65-80¢) are *negative-CLV*.
Spreads are designed to live at 50/50 anyway and the entire spread book
runs 82% positive CLV at +1.2¢ mean.

## 5. Predictive vs reactive

For each pre-game fill, we pulled the 30 min of token-price history
*before* the fill and computed the drift in their direction.

| Behavior | n | Share | Mean drift | Mean CLV | % pos | $-CLV captured |
|---|---:|---:|---:|---:|---:|---:|
| **Predictive (flat tape ±1¢)** | **239** | **65%** | +0.2¢ | +0.9¢ | 72% | **$60.9k (76%)** |
| Reactive (chasing momentum) | 100 | 27% | +2.5¢ | +1.1¢ | 66% | $16.0k (20%) |
| Contrarian (counter-trend) | 28 | 8% | −3.3¢ | +1.3¢ | 68% | $3.3k (4%) |

**~2/3 of their entries are on a flat tape.** They fire *before* the price
moves, then the market drifts toward them. That's the textbook signature
of an information edge that arrives faster than the order book absorbs
it — not a momentum-chase masquerading as edge.

## 6. Operating-model hypothesis (revised, consistent with all evidence)

**Earlier hypothesis (lineup-news trader) — falsified by the data.**
Touched games do NOT have more starter DNPs, more star DNPs, or more
pre-tip price volatility than untouched games. The selection signature
is teams + spread band + day-of-week, not "games with breaking news."

**Updated hypothesis: team-specialization model trader.**

1. They cover a **watchlist of ~10 franchises** they know deeply
   (LAL, TOR, DET, GSW, DEN, PHX, MEM, ORL, …) — over-picked vs base
   rate. They explicitly avoid Mavs/Clippers/Jazz/Kings/Wizards/Thunder/
   Rockets — the "quiet" teams.
2. They prefer **3-6 point spread games** — competitive, where small
   probability mispricings have leverage.
3. They wait for the **official inactive list at −30 min** before tip,
   not because they're trading news shocks (touched-game news intensity
   is average) but because that's when *all* information is in and
   their model can issue a clean signal.
4. Their model produces small (~1¢) mispricings vs Polymarket consensus
   on watchlist teams. They fire on a flat tape (65% of fills) — they're
   leading the market, not chasing it.
5. The market drifts to their fill over the next 15-50 minutes; that's
   their CLV.
6. By −5 min, consensus has caught up; trades there are negative CLV.
7. They press up if the price keeps moving, never average down, and
   ride to resolution without selling.

**Why this hypothesis is more durable than the news-arb framing:**
- News-arb edges erode as competitors copy the news source.
- Team-specific model edges only erode when a competitor builds the
  same model — much higher barrier.
- Consistent with their growing trajectory and the fact that they're
  not trying to fire fastest (median fill is 92 min before tip,
  not 1 min after lineup news).

## 7. Honest caveats

- **CLV is vs Polymarket consensus, not vs Vegas.** They could be a fast
  Vegas-follower; that's still real edge but the moat is "Polymarket is
  slow to incorporate Vegas," which is arb-able.
- **Edge is small per fill** (~1¢ ≈ 1-2 bps EV at $15k mean notional).
  Fees, slippage, and partial fills could eat half of it for someone
  copying.
- **Realized PnL doesn't ratify CLV on this sample.** +$84k on $7M ≈ 1%
  ROI. CLV says they should be up more; they got unlucky. Variance is
  large enough to mask edge for 6+ months.
- **Sample is medium, not large.** 367 fills is enough for 6σ on CLV
  but not enough to know if the strategy survives a season change, rule
  change, or wave of new copy-traders.
- **Calibrated bet:** ~80% probability the edge is real and repeatable
  through the rest of this NBA season; ~50% probability it survives
  next season at the same magnitude.

## 8. Practical takeaways

**Copy-trade filter (highest conviction):**
- Bet type: spread (cleanest CLV: +1.2¢, 82% pos)
- Timing: 15-50 min pre-tip
- Entry price: 35-55¢
- Game: 3-6 point spread, on a watchlist team
- Drift over prior 30 min: < ±1¢ (flat tape)
- Sizing: small flat sizes — do *not* mirror their notional. Variance
  on single NBA games is too large for a $15k+ ticket if you're trying
  to extract a 1¢ edge.

**Don't:**
- Fire in the last 5 min before tip (CLV cliff, 43% positive).
- Copy their longshot dog entries (sub-25¢ — high variance, weak edge).
- Copy their heavy-favorite moneyline entries (65-80¢ — *negative* CLV).
- Try to fade them. They're net positive vs consensus.

## 9. Cross-book CLV (vs Vegas) — they beat Vegas too

The decisive skill test. For each pre-game moneyline BUY (n=204 with
matchable DraftKings closing odds), compare entry price to:
- Polymarket closing price (already in §4)
- DraftKings closing implied probability, vig-removed

| Comparison | Mean CLV | % pos | t-stat | p-value |
|---|---:|---:|---:|---:|
| vs Polymarket close | +0.92¢ | 66% | +4.47 | 1e-05 |
| **vs Vegas DK (vig-removed)** | **+0.69¢** | **56%** | **+3.31** | **0.0011** |
| vs Vegas DK (raw with vig) | +2.59¢ | 89% | +11.89 | 4e-25 |

**Vig-removed CLV vs Vegas of +0.69¢ at p=0.0011 (3σ) — they have
genuine model edge, not just Polymarket-vs-Vegas lag arbitrage.**

Four-quadrant breakdown:

| | n | Share |
|---|---:|---:|
| Beat both Polymarket and Vegas | 103 | **50.5%** |
| Beat Polymarket only (lag arb) | 31 | 15.2% |
| Beat Vegas only (PM ahead of news) | 12 | 5.9% |
| Beat neither | 58 | 28.4% |

50.5% beating both is well above 25% random.

**Decomposition of the CLV signal:**
- ~70% (+0.69¢ of +0.92¢) is genuine model alpha vs the broader
  betting-market consensus.
- ~30% is Polymarket-vs-Vegas lag arb on top.

**Updated durability bet (revised up from prior estimates):**
- ~90% this NBA season (strong)
- ~65% next season (model edges decay slowly; lag-arb component will
  erode first as more arb traders arrive on Polymarket)

## 10. Other open questions

1. **Within-watchlist refinement** — among the over-picked teams,
   which ones drive the CLV? Aggregate CLV per team would tell us if
   it's all coming from 1-2 teams (concentration risk) or evenly spread
   (broad model).
2. **Maker vs taker** — pull each trade's maker/taker flag from the
   CLOB. If they're 100% taker on a 1¢ edge, frictions could be eating
   ~half of the realized PnL.
3. **Sizing function** — does notional scale with the size of the
   mispricing, or is it flat? A model-driven trader should size up
   when the model says larger edge.

## 11. Lag-arb baseline (notebook 03) — falsified

**Hypothesis**: a model that predicts PM tip price using only Vegas DK
implied prob would recover the ~+0.23¢ "PM-vs-Vegas residual" component
of Countryside's CLV.

**Result**: PM tip-price and Vegas DK vig-removed are extremely tightly
correlated (Pearson ρ = 0.9982 across n=92 settled NBA moneyline games,
median |diff| = 0.71¢, 95% PI [−1.67, +2.17]¢). There is **no meaningful
lag-arb opportunity** at tip-time.

The +0.23¢ "PM-vs-Vegas margin" we measured for Countryside is therefore
**a side-effect of his own market impact** — when he buys, the price
moves up — not an arbable inefficiency.

Implication: the entire +0.92¢ CLV vs Polymarket ≈ his +0.69¢ vs Vegas
+ his own price impact. Replicating his edge requires a **real
predictive model that beats Vegas**, not a lag-arb over Polymarket.

## 12. Tested and falsified hypotheses

These were investigated and ruled out — saved here so future cycles
don't re-test them.

- **"Pick injury-affected games"** — touched games have 23.5% rate of
  team-#1-scorer DNP vs 34.5% on untouched. They actually pick
  games where stars play, not where they sit (z = −2.08).
- **"Pick volatile/news-heavy games"** — pre-tip price movement is
  statistically equal between touched and untouched (Welch p ≈ 0.36
  on both ML and Spread).
- **"Trade lineup-news shocks"** — the news-arb framing predicts
  touched games would have above-average starter DNPs, news intensity,
  and price volatility. None of those hold. Their CLV is real but the
  source is not breaking news.
