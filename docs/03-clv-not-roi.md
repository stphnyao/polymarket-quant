# CLV, not ROI

The tennis model beat the closing line with a t-statistic of 3.28 and lost
money. Both facts are true, both are informative, and the gap between them is
the most useful thing in this repository.

## The numbers

Across 251 settled paper bets:

| Metric | Value |
|---|---|
| Mean CLV | **+0.0269** (t = 3.28) |
| Zero-edge null | −0.0048 |
| ROI | **−8.7%** |
| Record | 124W–127L (49.4%) |

And on real money, 13 settled orders: **−21.7%**.

A model that reliably beats the closing price should, in the long run, make
money. This one demonstrably beat the close and demonstrably lost. Working out
why is more valuable than either number alone.

## What CLV is and why it stabilises first

Closing-line value is the difference between your entry price and the market's
final price before resolution. Bet at 0.42, market closes at 0.47, your CLV is
+0.05.

It matters because the closing line is the best public estimate of true
probability — the price after all information and all money have arrived.
Consistently buying below it means you are early to something real.

The statistical advantage is that CLV is measured on **every** bet, immediately,
as a continuous value. ROI is measured only on settled bets, as a lumpy binary
outcome times a stake. For a given sample size, CLV carries far more information.

Concretely: at n=251, a mean CLV of +0.0269 reaches t=3.28 — comfortably
significant. The ROI over those same 251 bets is −8.7%, which at these stakes is
statistically indistinguishable from zero, from −20%, or from +10%. One of these
two measurements is telling you something. The other is mostly noise wearing a
percent sign.

This shows up cleanly month to month:

| Month | CLV | ROI |
|---|---|---|
| May | +0.0224 | −24.2% |
| June | +0.0337 | +11.6% |
| July | +0.0197 | +11.0% |

CLV is stable and positive throughout. ROI swings 36 points between adjacent
months on the same strategy. If you steer on ROI at this sample size you will
chase noise every month.

## Why positive CLV still lost money

**Execution costs are not in CLV.** CLV is measured against the quoted price.
Live fills land at the ask, and the realised half-spread here runs about 0.5¢.
That is why the zero-edge null is −0.0048 rather than 0: a strategy with no edge
loses half a cent per round trip. A raw CLV of +0.027 is closer to +0.022 net,
and that is before considering that the closing line you are measured against is
itself sometimes unavailable at size.

**The edge was not uniform.** Sliced by entry price, CLV concentrates sharply:

| Entry band | n | CLV | ROI |
|---|--:|--:|--:|
| < 0.30 | 23 | −0.0206 | −17.1% |
| 0.30–0.45 | 85 | **+0.0533** | **+27.7%** |
| 0.45–0.55 | 66 | +0.0413 | −2.7% |
| 0.55–0.70 | 54 | +0.0046 | −48.5% |
| > 0.70 | 23 | −0.0130 | −10.7% |

The middle bands carry the edge; the extremes destroy it. Aggregate ROI averages
a real edge together with a real anti-edge and lands slightly negative. The
plausible mechanism is calibration: the isotonic fit has fewest samples at the
extremes, and those are exactly the prices where the market is hardest to beat.

**Variance at small stakes.** 251 bets at $1–2 is not enough to resolve an ROI
question, no matter how carefully you compute it.

## The trap in that table

That entry-price finding is the most exciting result in the dataset and it is
**not yet a finding**. Five bands were tested against the same 244 bets that
suggested the effect. The best-looking band is therefore biased upward by
construction — with five slices of a noisy sample, something will look
excellent whether or not anything is there.

A few things make it more plausible than pure data-mining:

- It survives scaling by `p(1−p)` and in log-odds, so it is not simply "mid-priced
  markets have more room to move."
- In-band CLV is positive in May, June *and* July (+0.0390 / +0.0597 / +0.0410),
  with out-of-band negative in all three.
- The broader claim — that this model beats the close across most slices — holds
  independently: ATP t=+3.67, Grass +3.31, Clay +2.17, Grand Slam +3.20,
  underdogs +3.44. That breadth is better evidence than any single band.

And one thing that argues against over-reading it: an earlier version of this
analysis claimed the same split replicated on the LoL book. It does not. That
claim was made on ROI (+15.5% in-band vs −2.1% out); measured on CLV, LoL in-band
is *behind* the close at −0.0177, t=−2.25. The apparent replication was an
artifact of judging on the noisier metric — the exact error this document is
about, made by the same person who wrote the document.

So the band gates live execution only. Paper logging continues across the full
price range, so the hypothesis can be tested out-of-sample at no cost. The
honest status is: promising, unconfirmed, and structurally prone to being
overstated.

## Practical rules

1. **Judge on CLV; report ROI.** CLV is the steering signal at realistic sample
   sizes. ROI is the thing you ultimately care about but cannot yet measure.
2. **Set the null to your execution cost.** "Positive CLV" is the wrong bar. The
   bar is CLV above the half-spread you actually pay — here, −0.0048.
3. **Slice, but discount what slicing finds.** Testing five bands and reporting
   the best one is a selection procedure, not a discovery. Pre-register the split
   and confirm it forward.
4. **Track the metric that generalises.** The LoL "replication" existed only on
   ROI. Had it been checked on CLV first, it would never have been believed.
5. **Beating the close is necessary, not sufficient.** It says you are early. It
   says nothing about whether you are early by more than it costs you to act.
