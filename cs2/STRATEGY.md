# CS2 Favorite Calibration Strategy

Status: live micro pilot as of 2026-06-07.

## Theory

The edge is not a team-strength model. It is a behavioral/market-shape
edge: in recent Polymarket CS2 match-winner markets, favorites have
resolved above their pre-start prices. The strategy therefore buys only
the favorite, and only while a rolling calibration says the favorite
underpricing regime is present.

Model:

```text
p_cal_fav = sigmoid(intercept + gamma * logit(favorite_price))
edge      = p_cal_fav - favorite_ask
```

`gamma > 1` means favorites are empirically underpriced relative to a
well-calibrated market. If `gamma <= 1.05`, the strategy stands down.

## Production Candidate Rule

Use `cs2_favorite_calibration_v1`:

- Fit on the trailing 60 days of resolved PM-listed CS2 matches.
- Require at least 500 calibration rows.
- Require calibration gamma >= 1.05.
- Buy only the favorite side.
- Use current CLOB best ask for the favorite side.
- Require favorite ask between 0.75 and 0.90.
- Require `p_cal_fav - favorite_ask >= 0.02`.
- Live micro target: $1 notional. CLOB precision can make the smallest
  valid order slightly larger, capped at $2.
- Live safety caps: $5 daily spend, $2 wallet reserve, duplicate-token
  protection, and no trades within 10 minutes of scheduled start.

The 0.75-0.90 band is intentionally conservative. The broader 0.70-0.90
band also backtests positive, but lower favorite prices were noisier and
less compelling after adding ask/spread realism.

## Backtest

Run:

```bash
python3 cs2/scripts/favorite_strategy.py backtest
```

Default rolling policy result:

- Window: monthly walk-forward, 60-day trailing calibration.
- Test months: January 2026 through June 2026.
- January stood down because gamma was below the regime gate.
- Bets: 854.
- Wins: 734.
- Win rate: 85.95%.
- PnL: +46.09 units on $1 notional per bet.
- ROI: +5.40%.
- Average entry price: 0.816.

Monthly PnL after the regime gate:

| Month | Bets | Win Rate | PnL | ROI |
| --- | ---: | ---: | ---: | ---: |
| 2026-02 | 164 | 90.24% | +16.32 | +9.95% |
| 2026-03 | 262 | 83.21% | +5.33 | +2.03% |
| 2026-04 | 209 | 87.08% | +14.77 | +7.07% |
| 2026-05 | 213 | 84.98% | +9.40 | +4.41% |
| 2026-06 | 6 | 83.33% | +0.27 | +4.47% |

## Model-Assisted Candidate

The first CS2 team-state model is not strong enough to trade by itself.
The useful version is a veto layer on top of the favorite strategy:

```text
base_bet = favorite calibration rule passes
keep     = p_blend_favorite - favorite_ask >= 0.02
```

Where `p_blend_favorite` is the state-only HistGBDT model probability after
Platt calibration and Benter blending with the market, fit only on the
prior walk-forward calibration slice.

Run:

```bash
python3 cs2/scripts/model_assisted_strategy.py
```

Default result:

- Base favorite bets: 854.
- Base favorite PnL: +46.09 units.
- Base favorite ROI: +5.40%.
- Model-assisted bets: 459.
- Model-assisted win rate: 88.02%.
- Model-assisted PnL: +37.07 units.
- Model-assisted ROI: +8.08%.

Monthly model-assisted result:

| Month | Bets | Win Rate | PnL | ROI |
| --- | ---: | ---: | ---: | ---: |
| 2026-02 | 63 | 93.65% | +10.68 | +16.95% |
| 2026-03 | 164 | 85.37% | +6.98 | +4.26% |
| 2026-04 | 125 | 87.20% | +9.32 | +7.46% |
| 2026-05 | 106 | 89.62% | +9.92 | +9.36% |
| 2026-06 | 1 | 100.00% | +0.16 | +16.28% |

Threshold check:

| Blend Favorite Edge | Bets | PnL | ROI |
| ---: | ---: | ---: | ---: |
| >= 0.00 | 783 | +43.58 | +5.57% |
| >= 0.01 | 661 | +42.19 | +6.38% |
| >= 0.02 | 459 | +37.07 | +8.08% |
| >= 0.03 | 256 | +19.18 | +7.49% |
| >= 0.05 | 60 | +3.12 | +5.21% |

Interpretation: the model is useful as a confirmation filter, not as the
source of the edge. The 0.02 threshold improves ROI while leaving enough
volume to evaluate forward.

## Live Paper Scan

Run:

```bash
python3 cs2/scripts/model_assisted_live_strategy.py scan --no-discord
```

To log paper rows:

```bash
python3 cs2/scripts/model_assisted_live_strategy.py scan --write-csv --no-discord
```

To post Discord paper signals, set:

```bash
CS2_DISCORD_WEBHOOK=https://discord.com/api/webhooks/...
```

Then run without `--no-discord`.

The scanner posts/logs "no order placed" paper decisions. It uses live CLOB
best asks, not historical last-trade prices. The deployed scanner trains the
state-only HistGBDT model at scan time, fits Platt and Benter calibration on
the trailing calibration slice, and applies the model as a veto layer.

Recurring VPS scan:

```bash
python3 cs2/scripts/model_assisted_live_strategy.py scan --write-csv
```

The production runner is `scripts/run_favorite_scan.sh`, defaulting to
model-assisted mode. It posts only fresh BET signals by default
(`--notify bets`) and records sent model-assisted alerts in
`data/model_assisted_alert_state.json`, so the same event is not reposted on
every timer run. To force a diagnostic preflight, run with
`--notify all --no-dedupe-alerts --no-discord`.

Set `CS2_STRATEGY_MODE=favorite` to fall back to the favorite-only scanner.

Paper signal systemd units:

```bash
cs2/systemd/paper-cs2-favorite-scan.service
cs2/systemd/paper-cs2-favorite-scan.timer
```

Default schedule: every two hours at `:07` UTC.

Live micro systemd units:

```bash
cs2/systemd/paper-cs2-model-assisted-live.service
cs2/systemd/paper-cs2-model-assisted-live.timer
```

Default schedule: every 15 minutes. Live execution still requires
`CS2_LIVE_EXECUTE=1` and `CS2_DISABLE_LIVE_AUTOTRADE=0`.

## Current Caveats

- Historical PnL still uses pre-start last-trade style price history, not
  full historical executable ask books.
- Live signals must collect forward CLV and fill-quality evidence before
  any size increase.
- This strategy deliberately ignores team/player fundamentals; it should
  fail fast if the favorite-underpricing regime disappears.
- The model-assisted scanner is approved only for micro real orders under
  the current caps.
- CS2 markets can be thin. Real-money deployment needs max spread,
  minimum depth, duplicate-event protection, settlement, and daily loss
  caps.

## Promotion Gate

Do not move beyond the micro pilot until all are true:

- At least 100 forward paper signals have settled.
- Forward paper ROI is positive after conservative ask fills.
- Average CLV is positive.
- No single month or 50-bet rolling window shows a large drawdown.
- Gamma remains above 1.05 in live recalibrations.
