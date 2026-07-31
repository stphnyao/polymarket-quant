# wx-paper-trade

Log-only paper-trading worker for Polymarket weather (daily-temperature) markets.

## What it does

Every hour via cron, for any of 11 US cities currently in their **9 AM local hour**:

1. Pulls yesterday's METAR aggregates (IEM ASOS) for the resolution station
2. Pulls latest GFS-MOS run available before market 9 AM (IEM MOS)
3. Pulls today's ECMWF-IFS025 forecast (Open-Meteo)
4. Pulls today's HRRR forecast (Open-Meteo)
5. Applies the per-city OLS model from `models/{STATION}_model.parquet`
6. Integrates the predicted Gaussian over each Polymarket bucket → P(bucket)
7. Pulls Polymarket's live order book (CLOB) for each YES token
8. Logs row to `data/predictions_{YYYY-MM}.csv`
9. Sends a Discord summary; pings on |edge| ≥ 5pp

## What it does NOT do

- No transactions
- No private keys
- No writes outside `./data/` and `./logs/`
- No imports from `/opt/polymarket-weather/` or `/opt/polymarket_weather/`

## Layout

```
wx-paper-trade/
├── worker.py                    # main script
├── models/                      # per-city OLS coefficients + climatology (~100KB total)
│   ├── KLGA_model.parquet       # intercept + 10 betas + sigma
│   ├── KLGA_climatology.parquet # 366-day Fourier(K=1) climatology
│   └── … (11 cities)
├── data/                        # CSV log output
│   └── predictions_2026-05.csv  # appended per run
├── logs/                        # worker.log
├── requirements.txt
├── run.sh                       # entrypoint that activates venv
└── .env.example
```

## Setup

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # edit if rotating webhook
```

## Cron entry

```cron
# Hourly at minute 5 — gives MOS bulletins time to publish
5 * * * * /opt/wx-paper-trade/run.sh >> /opt/wx-paper-trade/logs/cron.log 2>&1
```

The worker self-determines which cities are in their 9 AM hour and silently no-ops otherwise — so most hourly invocations write nothing.

## Schedule (UTC) of expected fires

```
13:00 UTC  → NYC, Atlanta, Miami      (EDT 9 AM)
14:00 UTC  → Chicago, Dallas, Austin, Houston    (CDT 9 AM)
15:00 UTC  → Denver                   (MDT 9 AM)
16:00 UTC  → LA, SF, Seattle          (PDT 9 AM)
```

(Standard time shifts each by +1 UTC hour during the standard-time half of the year.)

## Validating the data after a few days

After ~3 days of runs, sanity-check the CSV:

```python
import pandas as pd
df = pd.read_csv('data/predictions_2026-05.csv')
print(df.groupby('city').size())
print(df.groupby('city')[['p_model','market_mid','edge']].mean().round(3))
```

After ~30 days we'll have ~10,000 rows and can compute realized P&L on actual outcomes.
