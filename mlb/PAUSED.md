# MLB live trading paused — 2026-07-26

## Why
Across 655 settled bets with real closing-line value, **no MLB variant beats
the market**. Measured execution cost is 0.0048/bet (realized fills land at
the quoted ask; the half-spread is ~0.5c), so the zero-edge null for mean CLV
is -0.0048. Every variant sits below it:

    variant   n     mean CLV   vs null      t      ROI
    H1      252     -0.0080    -0.0032   -4.39    +3.7%
    D1      195     -0.0071    -0.0023   -2.73    -4.2%
    D2       99     -0.0073    -0.0025   -1.48   -11.3%
    D12      65     -0.0068    -0.0020   -0.93    -5.8%

H1's +3.7% ROI is the reason it previously looked like the best variant, but
it is the furthest behind the close of any of them. Positive P&L with
negative CLV is variance, not edge.

## What is paused
Real-money order placement only. All `MLB_DISABLE_*_AUTOTRADE` flags are 1.

## What still runs
The full paper pipeline — pretip, per-game, refresh, settle. Paper decisions
cost nothing and are the only way to keep measuring MLB's CLV, so the data
keeps accruing while it is paused.

## To resume
Set the relevant flag back to 0 in `.env`. Resume only on evidence of
positive CLV against the -0.0048 null, not on ROI.
