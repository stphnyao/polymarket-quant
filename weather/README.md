# Polymarket Weather Forecast Arbitrage Bot

Automated trading bot that exploits pricing inefficiencies in Polymarket weather temperature prediction markets using ensemble weather forecasts.

## How It Works

1. **Discover** active weather markets on Polymarket (20 cities, daily high temperature)
2. **Forecast** daily high using GFS or ECMWF ensemble models (31-51 members) with per-city bias correction
3. **Signal** — find 3-bucket clusters (center ± 1°) where combined forecast probability exceeds combined market ask price
4. **Trade** — buy YES on all 3 buckets with equal shares via Polymarket CLOB
5. **Monitor** — rebalance cluster if forecast shifts, exit if edge disappears
6. **Resolve** — one bucket wins $1/share, other two go to $0. Profit = payout - total cost

## Architecture

```
Open-Meteo Ensemble API          Polymarket Gamma API
    (GFS / ECMWF)                  (Market Discovery)
         │                               │
         ▼                               ▼
   weather_client.rs              discovery.rs
         │                               │
         └──────────┬────────────────────┘
                    ▼
            weather_signal.rs
          (bias correction, METAR
           rounding, cluster edge)
                    │
                    ▼
               main.rs
          (scan → signal → trade
           → monitor → rebalance)
                    │
              ┌─────┼──────┐
              ▼     ▼      ▼
          clob.rs  risk.rs  discord.rs
         (orders) (P&L)   (alerts)
```

## Dual-Model Selection

The bot uses the statistically validated best model per city (p<0.05, leave-one-out stable):

| Model | Cities | Why |
|-------|--------|-----|
| **GFS** | NYC, Miami, Chicago, Atlanta, Dallas, Toronto, Singapore, Buenos Aires | GFS MAE 1.4° vs ECMWF 2.9° for US (p=0.0000) |
| **ECMWF** | Seoul, Munich, Lucknow, London, Paris, Tokyo, Shanghai, Seattle, others | ECMWF MAE 0.9° vs GFS 1.7° for Asia (p=0.0000) |

See [docs/FORECAST_ACCURACY.md](docs/FORECAST_ACCURACY.md) for the full analysis.

## Per-City Bias Correction

Each city has a measured systematic bias (actual - model) applied to forecasts before cluster selection:

- **NYC**: +1.3°F (GFS underestimates high by 1.3°F)
- **Paris**: +0.8°C (ECMWF underestimates by 0.8°C)
- **Singapore**: +0.6°C
- **Seoul**: +0.8°C
- **Lucknow**: -0.5°C (ECMWF overestimates)

## 3-Bucket Cluster Strategy

Instead of betting on a single temperature bucket (risky — models have 1-2° MAE), the bot buys 3 adjacent buckets centered on the bias-corrected forecast:

```
ECMWF says Paris high = 15.1°C
Bias correction: +0.8°C → adjusted = 15.9°C
Center bucket: 16°C
Cluster: buy 15°C YES + 16°C YES + 17°C YES

Edge = cluster_probability - sum(3 ask prices)
     = 98% - 54% = +44%

One of the 3 pays $1/share. Total cost ~$0.54/share.
```

## Rebalancing

When the forecast shifts, the bot automatically rebalances:

```
Before: holding 14°C + 15°C + 16°C (centered on 15°C)
Forecast shifts: 15.1°C → 16.3°C (bias-corrected)
After:  sell 14°C, keep 15°C + 16°C, buy 17°C

Only trades the legs that changed. Shared legs stay untouched.
```

## Resolution

Polymarket weather markets resolve based on the highest temperature recorded by the Weather Underground weather station (METAR data from airport stations like KLGA, ZSPD, EGLC). The bot uses the exact station coordinates, not city centers.

METAR reports whole degrees (°C for international, °F for US). The bot accounts for this rounding when computing bucket probabilities.

## Configuration

```bash
polymarket-weather-rs [OPTIONS]

Options:
  --scan-interval-minutes <N>    Scan frequency (default: 5)
  --min-edge <F>                 Minimum cluster edge to trade (default: 0.08 = 8%)
  --kelly-fraction <F>           Kelly sizing fraction (default: 0.25)
  --max-trade-usd <F>            Max per trade (default: 2.0)
  --initial-capital <F>          Starting capital (default: 20.0)
  --lookahead-days <N>           Days ahead to scan (default: 3)
  --live                         Enable live trading (default: dry-run)
```

## Environment Variables

```bash
# Required for live trading
POLYMARKET_PRIVATE_KEY=0x...
POLYMARKET_API_KEY=...
POLYMARKET_API_SECRET=...
POLYMARKET_PASSPHRASE=...
POLYMARKET_FUNDER=0x...           # Proxy wallet address

# Optional
RELAYER_API_KEY=...               # For gasless redemption
DISCORD_WEBHOOK_URL=https://...   # Trade/forecast notifications
RUST_LOG=info                     # Log level
```

## Deployment

```bash
# Build
cargo build --release

# Deploy to VPS
REMOTE_HOST=your.vps.ip ./deploy.sh

# Or manually
scp target/release/polymarket-weather-rs root@vps:/opt/polymarket-weather/
scp .env root@vps:/opt/polymarket-weather/
scp polymarket-weather.service root@vps:/etc/systemd/system/
systemctl enable --now polymarket-weather

# Monitor
journalctl -u polymarket-weather -f
```

## Discord Notifications

The bot sends alerts for:
- **Cluster buy** — 3-bucket entry with model, shares, edge
- **Cluster check** — periodic health with raw/adjusted forecast, probability, P&L
- **Forecast change** — when a new model run shifts predictions
- **Rebalance** — when cluster legs are sold/bought to follow forecast
- **Exit** — when positions are sold (early realization at $0.99, or negative edge)
- **Errors** — order failures, balance issues

## Risk Management

- Reserve $3 per active cluster for rebalancing
- 30-minute cooldown between rebalance attempts per cluster
- On-chain balance verification at startup and every 30 minutes
- Each bucket must have >1% ensemble probability
- All 3 buckets must have ask-side liquidity (depth ≥ 5 shares)
- Position persistence survives restarts (positions.json)
- Per-cluster sunk cost tracking for accurate P&L

## Smart Forecast Caching

Forecasts are fetched from Open-Meteo with adaptive caching:

| Time (UTC) | Window | Cache Duration |
|-----------|--------|---------------|
| 03:00-04:30 | GFS 00z release | 1 minute |
| 09:00-10:30 | GFS 06z release | 1 minute |
| 15:00-16:30 | GFS 12z release | 1 minute |
| 21:00-22:30 | GFS 18z release | 1 minute |
| All other times | No release expected | 30 minutes |

Content hashing detects actual model updates. Once all 20 cities captured for a window, polling stops until the next window.

## Source Files

| File | Lines | Purpose |
|------|-------|---------|
| `main.rs` | 1006 | Event loop: scan → signal → trade → monitor → rebalance |
| `clob.rs` | 693 | Polymarket CLOB API (orders, balances, order books, EIP-712 signing) |
| `weather_client.rs` | 375 | Open-Meteo ensemble API with smart caching |
| `discovery.rs` | 303 | Market discovery via Gamma API slug patterns |
| `weather_signal.rs` | 260 | 3-bucket cluster signals with bias correction and METAR rounding |
| `simple_relayer.rs` | 265 | Gasless token redemption via Polymarket Relayer API |
| `risk.rs` | 242 | Position tracking, P&L, sunk costs |
| `discord.rs` | 225 | Cluster-aware Discord notifications |
| `city.rs` | 88 | 20 cities with station coords, model assignment, bias values |
| `approval.rs` | 76 | CTF exchange approval warming |
| `config.rs` | 59 | CLI configuration |

## Documentation

- [docs/FORECAST_ACCURACY.md](docs/FORECAST_ACCURACY.md) — GFS vs ECMWF analysis, per-city MAE, statistical tests
- [docs/EXIT_STRATEGY.md](docs/EXIT_STRATEGY.md) — Edge-based exit and rebalance framework
