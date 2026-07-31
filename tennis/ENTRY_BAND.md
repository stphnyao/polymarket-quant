# Tennis entry-price band — forward test, started 2026-07-26

## The finding
Tennis CLV concentrates sharply by entry price. Measured over 244 settled
paper bets against a zero-edge null of **-0.0048** (the realised execution
cost: live fills land at the quoted ask, half-spread ~0.5c):

    band         n   mean CLV      t      ROI
    <0.30       23    -0.0206   -1.50   -17.1%
    0.30-0.45   83    +0.0533   +3.57   +29.4%
    0.45-0.55   65    +0.0413   +2.32    +0.5%
    0.55-0.70   50    +0.0046   +1.39   -47.6%
    >0.70       23    -0.0130   -0.42   -10.7%

Applied to the whole settled book: in-band **+15.8% on $170**, out-of-band
**-31.0% on $183**.

## Why it is probably not an artefact
- Not mechanical: survives scaling by p(1-p) and in log-odds, so it is not
  just "mid-priced markets have more room to move".
- Temporally stable: in-band CLV positive in May, June AND July
  (+0.0390 / +0.0597 / +0.0410); out-of-band negative in all three.
  ROI is noisy month to month, CLV is not — which is the point of CLV.
- CORRECTION (2026-07-26): this document previously claimed the split
  replicates on the LoL book. It does not. That was measured on ROI
  (+15.5% in-band vs -2.1% out); on CLV, LoL in-band is BEHIND the close
  (-0.0177, t=-2.25) and out-of-band is flat (+0.0006). MLB is behind in
  both bands. The band is specific to tennis.
- What does hold is that tennis beats the close across most of its slices,
  not just this band: ATP t=+3.67, Grass +3.31, Clay +2.17, Grand Slam
  +3.20, underdogs +3.44. That breadth is better evidence than any single
  band, and it is why the surface filter was left off.

Likely mechanism: model calibration degrades at price extremes, where the
isotonic fit has fewest samples and the market is hardest to beat.

## Why it is still only a forward test
Five bands were tested on n=244, so the best-looking band is biased upward.
The gate therefore restricts **live execution only**. `predict_today.py`
keeps logging BET rows across the full price range, so the band can be
validated out-of-sample from paper without costing anything.

## Configuration
    TENNIS_ENTRY_PRICE_MIN   default 0.30   (inclusive)
    TENNIS_ENTRY_PRICE_MAX   default 0.55   (exclusive)

Set both wide (e.g. 0.01 / 0.99) to disable the gate.

## How to judge it
After ~50 in-band live-eligible bets, compare in-band vs out-of-band mean CLV
on rows logged AFTER 2026-07-26 only. The band holds if in-band CLV stays
above -0.0048 and out-of-band stays below it. Judge on CLV, not ROI.

## Not changed
The live trader is still scoped to `ALLOWED_SURFACES={"Clay"}` and
`ALLOWED_TOURS={"wta"}` — the weakest slice in the book (WTA t=+1.66 vs ATP
+3.67; clay ROI -21.3%). It is dormant because clay season ended in May. That
scoping is a separate decision and was deliberately left alone.
