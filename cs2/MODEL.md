# CS2 Team-State Model v0

Status: research-only, not deployed.

## What This Model Is

`cs2_team_state_model_v0` is a first-pass CS2 model using only data we
already have from Polymarket-listed CS2 matches.

Features:

- prior PM-listed Elo state
- prior rolling win-form EMA
- prior match counts and match-count diffs
- rest days
- BO format
- tournament bucket
- log market volume
- optional team identity

It does not use HLTV ratings, player stats, roster changes, map pools,
bookmaker odds, or external match databases.

## Evaluation Method

Monthly walk-forward:

- core train: all matches before the calibration window
- calibration: trailing 45 days before the test month
- test: next calendar month

Model probabilities are Platt-calibrated on the calibration slice. A
Benter blend with market price is also fit on the calibration slice:

```text
p_blend = sigmoid(intercept + alpha * logit(p_model) + gamma * logit(p_market))
```

Artifacts:

- `data/historical/team_state_model_report_state.json`
- `data/historical/team_state_model_report_teamid.json`
- `data/historical/team_state_model_predictions_state.parquet`
- `data/historical/team_state_model_predictions_teamid.parquet`

## Results

State-only feature set:

| Model | Model Log-Loss | Market Log-Loss | Blend Log-Loss | Model AUC | Blend AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| ExtraTrees | 0.6755 | 0.5905 | 0.5916 | 0.5995 | 0.7357 |
| HistGBDT | 0.6800 | 0.5905 | 0.5898 | 0.5645 | 0.7371 |
| Logistic | 0.6770 | 0.5905 | 0.5924 | 0.5957 | 0.7340 |
| XGBoost | 0.6889 | 0.5905 | 0.5909 | 0.5842 | 0.7363 |

Team-ID feature set:

| Model | Model Log-Loss | Market Log-Loss | Blend Log-Loss | Model AUC | Blend AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| ExtraTrees | 0.6793 | 0.5905 | 0.5906 | 0.5643 | 0.7358 |
| HistGBDT | 0.6831 | 0.5905 | 0.5907 | 0.5531 | 0.7355 |
| Logistic | 0.6851 | 0.5905 | 0.5912 | 0.5352 | 0.7350 |
| XGBoost | 0.6884 | 0.5905 | 0.5914 | 0.5704 | 0.7352 |

## Read

The standalone model is not good enough. It is much worse than the market
on log-loss, and adding team IDs does not fix it.

The Benter blend sometimes slightly improves log-loss or creates positive
threshold PnL, but the signal appears to come mostly from market/favorite
shape rather than independent model strength.

Do not replace the current CS2 favorite-calibration paper strategy with
this model.

## Strategy Use

The one reasonable use is as a confirmation layer:

- start with `cs2_favorite_calibration_v1`
- keep only favorite bets where the state-only HistGBDT Benter blend has
  `p_blend_favorite - favorite_ask >= 0.02`
- continue to buy only the favorite

This improves the historical walk-forward profile from 854 bets at +5.40%
ROI to 459 bets at +8.08% ROI. That is a model-assisted candidate, not a
standalone model strategy.

Run:

```bash
python3 cs2/scripts/model_assisted_strategy.py
python3 cs2/scripts/model_assisted_live_strategy.py scan --no-discord
```

Artifacts:

- `data/historical/model_assisted_strategy_report.json`
- `data/historical/model_assisted_strategy_picks.parquet`

The VPS deployment uses the live scanner for paper alerts only. It trains
the state-only HistGBDT at scan time and applies the Benter-blend favorite
edge as a confirmation filter.

## Next Useful Model Step

A real CS2 model needs an external data feed:

- HLTV/PandaScore-style match history
- team/player ratings
- roster continuity
- map-pool and veto information
- BO1/BO3/BO5-specific ratings
- bookmaker odds for sanity checking and market translation

Without that, PM-listed-only team state is too thin and too selected to
compete with Polymarket prices directly.
