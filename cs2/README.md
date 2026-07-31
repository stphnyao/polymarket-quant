# CS2 Polymarket Research

Counter-Strike 2 research is intentionally separate from SC2/LoL.

Status:

- Polymarket has meaningful historical CS2 match-winner coverage.
- As of 2026-06-04 08:19 UTC, the live scanner found 25 upcoming CS2
  match-winner markets in the next 168 hours. Gamma's active flag still
  includes stale March match markets, so live scans must filter on
  `gameStartTime`.
- The first pass is a PM-listed-universe fallback model, not a clean
  standalone CS2 model. It uses only prior Polymarket-listed match results
  to build team state, then compares that pre-match state to Polymarket
  pre-tip prices.
- The useful signal in this pass is not the standalone Elo. It is a
  favorite/longshot calibration: recent Polymarket CS2 favorites have tended
  to resolve above their pre-start last-trade prices.

Pipeline:

```bash
python3 cs2/scripts/fetch_polymarket.py --phase 3
python3 cs2/scripts/fetch_polymarket.py --phase 4 --since 2025-09-01 --until 2026-06-04 --workers 16
python3 cs2/scripts/pm_universe_eval.py --price-buffer-sec 60
python3 cs2/scripts/favorite_strategy.py backtest
python3 cs2/scripts/favorite_strategy.py scan --no-discord
python3 cs2/scripts/model_assisted_strategy.py
python3 cs2/scripts/model_assisted_live_strategy.py scan --no-discord
```

Current corrected-cache result:

- Historical cache: 7,495 match events; 14,932 token histories, 14,391
  non-empty.
- Eval sample with one-minute pre-start cutoff: 6,658 rows from 2025-09-24
  through 2026-06-03; 5,094 out-of-sample rows after 2026-01-15.
- Market log-loss: 0.5921. Favorite-calibrated log-loss: 0.5907.
- Favorite-calibrated 2c threshold: 1,498 bets, 83.8% win rate, +51.74
  units on $1 notional per trade, +3.45% ROI. This uses actual token prices
  for both sides, not `1 - other_side`.
- Rolling 60-day calibration at 1c threshold: 1,875 bets, +57.75 units,
  +3.08% ROI. March was close to flat, so this is a candidate edge rather
  than a deployment-ready strategy.

Key caveat: pre-tip prices from CLOB `prices-history` are last-trade style
snapshots, not full executable asks. Treat P&L as directional research until
we add live order-book quotes, spread/slippage checks, and paper trading.

Strategy candidate:

- See `STRATEGY.md`.
- `cs2_favorite_calibration_v1` buys only CS2 favorites when a trailing
  60-day calibration shows favorite underpricing and the live ask is in the
  0.75-0.90 band with at least a 2c calibrated edge.
- Default rolling backtest: 854 bets, 85.95% win rate, +46.09 units on
  $1 notional, +5.40% ROI.
- `cs2_favorite_plus_state_model_v0` keeps only favorite-calibration bets
  where the state-only HistGBDT Benter blend also has at least 2c favorite
  edge. Historical walk-forward result: 459 bets, 88.02% win rate, +37.07
  units, +8.08% ROI.
- As of 2026-06-07, `cs2_favorite_plus_state_model_v0` is deployed as a
  live micro pilot on the VPS. It uses executable CLOB asks, $1 target
  notional, $2 max valid-order notional, $5 daily spend cap, $2 wallet
  reserve, duplicate-order protection, and a 10-minute minimum pre-start
  guard.

Team-state model:

- See `MODEL.md`.
- A first-pass PM-listed-only CS2 model was evaluated with monthly
  walk-forward validation. It does not beat the market as a standalone
  predictor, so standalone model betting is research-only. The deployed VPS
  scanner uses it only as a confirmation/veto layer on favorite bets.
