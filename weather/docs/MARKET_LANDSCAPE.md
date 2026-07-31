# Weather Prediction Market Landscape

*Research conducted March 17, 2026*

## Overview

Weather temperature prediction markets exist on at least 4 platforms with 110+ active daily markets across 24+ cities. The space is experiencing rapid growth — 50+ public trading bots on GitHub, most created in Feb-March 2026. This document covers the competitive landscape, known strategies, platform differences, and opportunities we may be missing.

## Platforms

| Platform | Markets | Resolution Source | Regulation | Access |
|----------|---------|-------------------|-----------|--------|
| **Polymarket** | 20+ cities, daily | Wunderground / NWS CLI | Crypto (Polygon), no CFTC | Global (US restricted) |
| **Kalshi** | 20 cities, daily | NWS CLI reports | CFTC-regulated DCM | US only |
| **Interactive Brokers** | 22 cities | NWS CLI reports | Broker-dealer | US + intl |
| **Robinhood** | 22 cities | NWS CLI reports | Broker-dealer | US only |

The same underlying bet (daily high temperature) is available on multiple platforms simultaneously, creating potential for cross-platform arbitrage.

## Who Trades These Markets

### Participant Types

1. **Bot operators** — The dominant class. 50+ public GitHub repos with automated GFS/ECMWF ensemble bots. Most scan every 5-15 minutes and trade when edge > 8-15%.

2. **ML/quant traders** — More sophisticated, using XGBoost, temporal transformers, and multi-model ensembles. One public repo achieved 1.067°F MAE vs NWS's 2.65°F MAE.

3. **Retail weather enthusiasts** — Manual traders using NWS forecasts and local knowledge.

4. **AI agent builders** — Using LLMs (Claude, GPT) for trade decisions and position sizing.

### Known Public Bots

| Repo | Approach | Platform |
|------|----------|----------|
| suislanchez/polymarket-kalshi-weather-bot | GFS 31-member ensemble | Both |
| Xeron2000/wedge | GFS ensemble + Telegram | Polymarket |
| EddieTGH/kalshi-weather-predictor | XGBoost + temporal transformer | Kalshi |
| Tyler-Irving/kalshi-weather-arbitrage-daemon | 5-provider ensemble | Kalshi |
| onchaindom/weatherbot | ECMWF 50-member ensemble | Polymarket |
| alanshen421/KalshiWeatherBot | NWS + Open-Meteo + Claude Opus | Kalshi |

## The Core Inefficiency

**Markets systematically overestimate weather uncertainty.**

Modern NWS/GFS/ECMWF forecasts have sub-1°F MAE for next-day predictions at key stations. But prediction markets price 3-4°F implied sigma — effectively treating tomorrow's weather as 3-4× more uncertain than it actually is.

This is the structural edge that all weather trading bots exploit:
```
Forecast accuracy:  ~1°F MAE (24hr forecast)
Market-implied:     ~3-4°F sigma
Edge:               The gap between model certainty and market uncertainty
```

The edge is largest for:
- Same-day forecasts (highest accuracy, markets haven't fully repriced)
- Tight ensemble spreads (high model confidence)
- Minutes after a new GFS/ECMWF run drops (before market adjusts)

## Strategies Used in Practice

### Strategy 1: Ensemble Probability (Most Common — What We Do)
- Fetch GFS/ECMWF ensemble forecasts
- Count members in each bucket → probability
- Trade when forecast_prob > market_price + edge_threshold
- Typically 8-15% minimum edge, quarter-Kelly sizing

### Strategy 2: Implied Volatility Arbitrage
- Compare forecast sigma (sub-1°F) against market-implied sigma (3-4°F)
- Use Student-t distribution (heavy tails) rather than normal
- Systematically sell overpriced volatility by buying the center

### Strategy 3: ML Ensemble
- XGBoost + temporal transformers with 40+ features
- Cyclical time encodings, polynomial features, rolling windows
- Achieves 1.067°F MAE (vs ~2.65°F for raw NWS)
- Converts continuous forecast to integer probability mass function

### Strategy 4: Multi-Source Forecast Merge
- Bayesian blending of NOAA, GFS, ICON, ECMWF, GEM
- Provider bias correction learned from settlements
- Lead-time accuracy scaling (same-day weighted 2×)
- Season-by-city specific standard deviations

### Strategy 5: Bonding + Tail Hedges
- Curve-scaled directional bets on center + tail hedges
- Uses Simmer API for forecast ingestion
- Captures both center probability and tail risk

## Resolution Mechanics (Critical)

### NWS CLI Reports

Most platforms now resolve using the **NWS Climatological Report (CLI)** for the official high temperature:

- The reporting period is **12:00 AM to 11:59 PM Local Standard Time (LST)**
- **LST is used year-round** — this means during daylight saving time, the reporting window is shifted by 1 hour compared to local clock time
- Only the **final** CLI report resolves the market — preliminary/mid-day DSM reports do not count
- The temperature is the official "max" from the ASOS station

### DST Transition Risk

During DST transitions (spring forward / fall back), many traders incorrectly assume the resolution window follows local clock time. This creates systematic mispricing around transition dates.

Example: In NYC during EDT (UTC-4), the CLI resolution window is midnight-midnight LST (EST, UTC-5), which means the "day" for resolution purposes runs from 1:00 AM EDT to 1:00 AM EDT the next day — not midnight to midnight local time.

### Rounding Process

For international markets using °C, the rounding chain introduces ambiguity:
```
Sensor reads (e.g., 11.7°C continuous)
→ ASOS records in whole °F (53°F)
→ Convert to °C (11.67°C)
→ Round to whole °C (12°C)
→ Convert back to °F (53.6°F)
→ Round to whole °F (54°F)
```
A displayed 12°C could originate from actual measurements between ~11.5-12.4°C.

### Polymarket Resolution Source

Polymarket market descriptions reference Weather Underground (wunderground.com) as the resolution source. However, wunderground sources its data from the same ASOS/METAR stations that produce the NWS CLI report. The values should match but there can be timing differences (wunderground may show preliminary data before the CLI is finalized).

## Wethr.net — The Missing Tool

[wethr.net](https://wethr.net) is a dedicated analytics platform for weather prediction markets:

### Features
- **18+ forecast models** including HRRR, NAM, RAP, NBM, GFS, ECMWF, ICON, GEM
- **Real-time SSE streaming** of observations (faster than polling)
- **Per-model accuracy tracking** — MAE, bias, RMSE per station per model
- **Cross-platform analytics** — tracks markets on Polymarket, Kalshi, IBKR, Robinhood
- **Resolution logic** — supports both NWS and wunderground resolution methods
- **Anomaly detection** — flags "suspect temperatures" in real-time

### API Tiers
- Free: basic access
- Developer: 300 req/min, 50K req/day, SSE streaming
- Developer+: model accuracy API, enhanced analytics

### Why This Matters for Us
We currently use 2 models (GFS, ECMWF) via Open-Meteo. Wethr.net provides 18+ models with accuracy tracking. The National Blend of Models (NBM) in particular blends GFS MOS, ECMWF, HRRR, and other inputs with statistical post-processing — this is the best freely available temperature forecast for US locations.

## What We're Doing That Others Aren't

| Feature | Us | Typical Bot |
|---------|-----|-------------|
| Dual model (GFS + ECMWF) | ✅ Per-city validated | ❌ Usually one model |
| Per-city bias correction | ✅ 14-day measured | ❌ Raw model output |
| 3-bucket cluster strategy | ✅ Hedges model error | ❌ Single-bucket bets |
| Rebalancing on forecast shift | ✅ Automatic | ❌ Buy and hold |
| Correct station coordinates | ✅ Airport stations | ❌ Many use city centers |
| METAR rounding in probability | ✅ Accounts for whole-degree rounding | ❌ Raw values |

## What Others Are Doing That We Aren't

| Feature | Gap | Impact |
|---------|-----|--------|
| ML ensemble (XGBoost + transformers) | We use raw GFS/ECMWF | Could reduce MAE from 1.5° to 1.0° |
| Multi-model blending (5+ sources) | We use 2 models | Better coverage of forecast uncertainty |
| Real-time observation streaming | We poll every 60s | Faster reaction to actual temperature data |
| Cross-platform arbitrage | Polymarket only | Missing price discrepancies on Kalshi/IBKR |
| Dynamic bias correction | Static 14-day values | Biases change seasonally and with model updates |
| Wethr.net integration | Not used | Access to 18 models, accuracy tracking, anomaly detection |
| NBM (National Blend of Models) | Not used | Best available US temperature forecast |
| LST/DST handling | Not implemented | Potential resolution window errors |

## Competitive Outlook

### Edge Compression Timeline
The space is experiencing rapid growth (50+ repos in 2 months). As more bots enter:
- Spreads will tighten (less edge per trade)
- Prices will adjust faster after model updates (shorter edge window)
- Liquidity may improve (more market makers)
- The easy edge (simple ensemble vs market) will disappear first

### Sustainable Advantages
To maintain edge as competition increases:
1. **Speed** — React to model updates within seconds, not minutes
2. **Accuracy** — ML ensembles with station-specific calibration
3. **Coverage** — International markets where fewer bots operate
4. **Sophistication** — Cluster strategies, dynamic rebalancing, cross-platform
5. **Data** — Proprietary observations or premium data feeds

### Risks
- Regulatory action on prediction markets could shut down platforms
- Weather model updates (annual GFS upgrades) can change bias patterns
- Competition from well-funded firms entering the space
- Liquidity withdrawal if market maker bots are turned off

## Opportunities to Explore

### High Priority
1. **Wethr.net API integration** — Access 18 models, real-time streaming, accuracy tracking
2. **Cross-platform arbitrage** — Same markets on Kalshi, IBKR, Robinhood
3. **Dynamic bias correction** — Rolling 30-day average instead of static values
4. **NBM model for US cities** — Better than raw GFS for US temperature forecasts

### Medium Priority
5. **ML ensemble** — Train XGBoost on historical forecast-vs-actual data per station
6. **LST/DST handling** — Correct resolution window calculation
7. **Precipitation markets** — Less bot competition than temperature
8. **Real-time observation monitoring** — Exit positions based on actual readings, not just forecasts

### Lower Priority
9. **Paid data feeds** — Premium weather APIs with faster access
10. **Hurricane/tornado markets** — Different strategy, different edge sources
11. **Seasonal strategy rotation** — Different approaches for different seasons

## Data Sources

| Source | URL | Cost | What It Provides |
|--------|-----|------|-----------------|
| Open-Meteo Ensemble | ensemble-api.open-meteo.com | Free | GFS (31m), ECMWF (51m) ensembles |
| Open-Meteo Forecast | api.open-meteo.com | Free | Deterministic forecasts, 16+ models |
| NWS API | api.weather.gov | Free | Official forecasts, observations, CLI reports |
| Iowa Environmental Mesonet | mesonet.agron.iastate.edu | Free | Historical METAR/ASOS observations |
| Aviation Weather | aviationweather.gov | Free | Real-time METAR data, 100 req/min |
| Wethr.net | wethr.net | Freemium | 18 models, SSE streaming, accuracy tracking, cross-platform |
| NOAA CDO | ncei.noaa.gov | Free | GHCN-Daily historical data (5-day lag) |

## References

- wethr.net/edu/trading-guide — Weather prediction market education
- wethr.net/edu/the-temperature — How temperature is measured and reported
- wethr.net/edu/nws-data-guide — NWS resolution source documentation
- github.com search: "polymarket weather" / "kalshi weather" — 50+ public trading bots
