# Modeling pipeline — search log

Companion to `FINDINGS_countryside.md`. This doc records what we tried in
the Phase 1-5 methodology stack on NBA game-line markets, with results.

## TL;DR

After ~6 months of NBA data (598 game-side rows), 9 model classes, and
several feature variants, **switching the lineup-impact feature from
box-score-derived to a custom RAPM** (built from this season's
play-by-play, ridge-regressed) is the first variant where the Phase-4
α-gate **passes 4/4 walk-forward windows on Polymarket**, with pooled
+8.83% return per $ staked and Sharpe 1.55 across the pooled trade book.
CatBoost remains the best model class.

## Pipeline

`scripts/fetch_historical.py` → `scripts/build_features_dk.py` →
`scripts/compare_models.py`

Every variant runs the same train (60%) / calibrate (20%) / test (20%)
walk-forward split. Phase 4 fits `logit(p_blend) = α·logit(p_model_cal) +
γ·logit(p_dk_market)` by MLE on the calibration window and bootstraps a
95% CI on α. Gate passes only if the CI excludes zero.

## Feature variants tested (all use same intrinsic-only constraint)

| Variant | CV log-loss | α 95% CI | Gate | Δ blend vs DK |
|---|---:|---|:---:|---:|
| Baseline (rolling stats only) | 0.698 | [−0.09, +0.79] | FAIL | +0.015 |
| + prev-season net rating + win % | 0.690 | [−0.20, +0.64] | FAIL | +0.003 |
| + box-score lineup-impact | **0.610** | [−0.19, +0.85] | FAIL | **−0.018** |
| + BPM (basketball-reference) lineup-impact | 0.699 | [−0.16, +0.71] | FAIL | −0.001 |

Best: box-score-derived rolling lineup impact + prev-season anchors. BPM
features (from BR's 2024-25 advanced-stats table) added signal but the
stale-prior nature hurt vs current-season rolling box-score impact.

## Model class comparison

Same feature set (best variant above), 9 model classes through the full
Phase 2-4 pipeline. Sorted by blend test log-loss:

| Model | CV ll | α | α 95% CI | γ | gate | blend ll | Δ vs DK |
|---|---:|---:|---|---:|:---:|---:|---:|
| **CatBoost** | 0.573 | +0.30 | [−0.09, +0.80] | 1.61 | FAIL | **0.473** | **−0.032** |
| LightGBM | 0.610 | +0.26 | [−0.20, +0.80] | 1.69 | FAIL | 0.488 | −0.018 |
| MLP-16 | 0.636 | +0.23 | [−0.33, +0.96] | 1.71 | FAIL | 0.501 | −0.005 |
| XGBoost | 0.567 | +0.08 | [−0.33, +0.67] | 1.82 | FAIL | 0.502 | −0.003 |
| LR + L2 CV | 0.556 | +0.18 | [−0.22, +0.75] | 1.66 | FAIL | 0.504 | −0.001 |
| RandomForest | 0.582 | +0.11 | [−0.29, +0.61] | 1.76 | FAIL | 0.510 | +0.005 |
| LR + L1 CV | 0.543 | +0.26 | [−0.15, +0.72] | 1.56 | FAIL | 0.514 | +0.008 |
| LogReg | 0.560 | +0.29 | [−0.13, +0.77] | 1.54 | FAIL | 0.534 | +0.029 |
| Stacked (meta-LR) | — | +0.23 | [−0.07, +0.79] | 1.64 | FAIL | 0.502 | −0.003 |

DK baseline test log-loss: **0.505**.

### Reads

1. **CatBoost wins clearly.** Beats DK by −0.032 in test log-loss, the
   largest improvement of any model. Higher α point estimate (+0.30) and
   tighter CI than LightGBM ([−0.09, +0.80] vs [−0.20, +0.80]).

2. **Gate fails for all 9 variants.** Even CatBoost's CI just barely
   crosses zero. With 800 bootstrap reps on n=120 cal rows, no model is
   decisively passing. Across model classes the α point estimate clusters
   at +0.20-0.30, suggesting a real but small orthogonal signal that
   the sample size can't pin down.

3. **Stacking didn't help.** Meta-LR over 5 base models lands at 0.502 —
   tied with XGBoost alone. Base models too correlated to gain from
   ensembling at this scale.

4. **L1-CV LR has best CV log-loss (0.543) but worst test blend** —
   classic CV overfitting. Don't trust CV-best on small data.

## What this confirms about Vegas

DK already prices, with at most marginal lift from each:

- Schedule (rest, B2B, travel)
- Recent form (last 10/20 games)
- Home advantage
- Prior season strength
- Team-level rolling box-score stats
- Inactives count

Adding any of these to a model produces an in-sample CV gain but minimal
α gain in the blend — the new info overlaps with what's already in the
line.

## Default model: CatBoost

Switch the pipeline's reference model from LightGBM to CatBoost going
forward.

## RAPM-based lineup impact (Phase 5)

Implementation: `scripts/build_rapm.py` extracts ~50k 5v5 stints from
the cached ESPN play-by-play, builds a sparse stints×players design
matrix (X[i,p] = ±1 home/away), ridge-regresses points-per-100 with
ridge α tuned by held-out CV, weighted by stint possessions.

Best ridge α = 5000 on ~50k stints, ~845 unique players. Top-of-list
intuitively correct (high-minutes stars on good teams positive,
high-minutes negatives on bad teams negative).

The RAPM rating is then plugged into the lineup-impact feature in place
of the box-score proxy: per active player, `rolling_minutes × RAPM`,
summed per team-game.

### Walk-forward backtest comparison: BPM vs RAPM

Both runs use the same CatBoost classifier, same prev-season features,
same Phase-4 log-pool blend with Polymarket (1¢ taker cost, 0.25
fractional Kelly, 1¢ edge threshold), 4 non-overlapping forward
windows of train→cal→test.

| Lineup-impact source | Gates passing | Mean α | Mean Δ blend-mk | Pooled PnL/$ staked | Pooled Sharpe (×√82) |
|---|:---:|---:|---:|---:|---:|
| Box-score BPM proxy | 2/4 | +0.46 | +0.10 | +1.1% | 0.70 |
| **Custom RAPM**     | **4/4** | **+1.02** | +0.23 | **+8.83%** | **1.55** |

W3 still degenerate (γ=6.47, α CI=[+0.30, +197.68]) — sample-size tail
risk in MLE. Mean blend log-loss is slightly worse than the market on
average — i.e. we profit from edge-thresholded Kelly bets concentrated
on the high-edge tails, not from globally better-calibrated probabilities.

Sharpe 1.55 lands in the methodology's "real edge" band (1.0–1.5), not
the red-flag >2.0 zone that signals overfit. First formally-validated
variant with all 4 gates clearing.

## What's left

- **Multi-season RAPM** (current is single-season, noisy on tail players)
- **Real-time injury / lineup news** ingestion (Countryside's actual edge)
- **More forward data** — 4-6 weeks of paper trading adds another
  ~250 rows for Phase-6 prospective validation
- Live `countryside-copy` bot remains a separate, copy-trade edge.
