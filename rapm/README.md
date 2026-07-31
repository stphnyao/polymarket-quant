# Polymarket — More Research

Notebook-driven research into individual Polymarket traders, looking for
copy-trade or fade opportunities.

## Layout

- `pm/polymarket.py` — Data API + Gamma + handle-resolver helpers
- `notebooks/01_countryside_research.ipynb` — full workup of
  [@countryside](https://polymarket.com/@countryside)
- `data/` — parquet caches (gitignored)

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name polymarket-more-research
```

Then open `notebooks/01_countryside_research.ipynb` and run top-to-bottom.
The full trade history pull caches to `data/trades_countryside.parquet`,
so re-runs are cheap.

## Adding another trader

Duplicate the notebook, change `HANDLE = '<new-handle>'` in the first
code cell, and re-run. The cache filenames key off `HANDLE` so each
trader's data is kept separate.

## Paper trading the RAPM model

Walk-forward backtest passes 4/4 gates on Polymarket with the
RAPM-based lineup-impact feature (see `MODELING_NOTES.md`). The paper-
trade pipeline lets us collect prospective forward data while we
research more.

```sh
# 1. Build/refresh RAPM ratings from cached play-by-play
python3 scripts/build_rapm.py

# 2. Train + freeze the inference artifact (CatBoost + isotonic + blend)
python3 scripts/train_artifact.py
# -> data/historical/artifact.pkl

# 3. Predict + log paper trades for today's NBA games
python3 scripts/predict_today.py
# -> appends rows to data/paper_trades.csv

# 4. Settle yesterday's bets after games go final
python3 scripts/settle_paper.py --refresh

# Daily cycle wrapper (intended for cron)
./run_daily.sh           # settle yesterday + predict today
./run_daily.sh --retrain # also retrain the artifact (weekly)
```

Defaults match the methodology that cleared the gates: 0.25 fractional
Kelly, 1¢ taker cost added to mid for fill price, 1¢ edge threshold on
mid. Tune via `--bankroll`, `--kelly-frac`, `--edge-threshold`.
