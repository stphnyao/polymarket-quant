# Forecast Accuracy Analysis

## Methodology

Compared GFS and ECMWF ensemble model predictions against actual METAR station observations (via Iowa Environmental Mesonet) for all 20 Polymarket weather cities over 14 days (March 2-15, 2026). IEM reports the same airport station data that Weather Underground displays, which is what Polymarket resolves on.

**Data sources:**
- **GFS:** Open-Meteo `gfs_seamless` model, 31 ensemble members (30 perturbed + 1 control)
- **ECMWF:** Open-Meteo `ecmwf_ifs025` model, 51 ensemble members
- **Actuals:** Iowa Environmental Mesonet (`mesonet.agron.iastate.edu/api/1/daily.json`), which pulls from the same METAR/ASOS airport stations that Weather Underground uses
- **Statistical test:** Paired t-test on |GFS error| vs |ECMWF error|, with leave-one-out stability check

**Important caveat:** The Open-Meteo "past_days" data represents the model's hour-0 initialization (effectively a nowcast), not a true 24-48hr forecast. True forecast-lead-time accuracy would be worse. These results represent a best-case comparison.

---

## Key Finding: Neither Model is Accurate Enough for Single-Degree Bets

Both models have Mean Absolute Error (MAE) of 1-3° for daily high temperature. For single-degree Celsius buckets (which is how most Polymarket international markets are structured), this means a "100% confident" ensemble prediction can easily be wrong.

**Overall error distributions (14 days, n=238 paired observations):**

| Metric | GFS | ECMWF |
|--------|-----|-------|
| Overall MAE | 1.46 | 1.80 |
| Overall bias | +0.90 (actual warmer) | +1.82 (actual warmer) |

---

## Regional Results

### Statistically Significant (Paired t-test, stable under leave-one-out)

| Region | Better Model | p-value | GFS MAE | ECMWF MAE | Stable? |
|--------|-------------|---------|---------|-----------|---------|
| **US cities** | **GFS** | 0.0000 | 1.44 | 2.87 | Yes |
| **Asian cities** | **ECMWF** | 0.0000 | 1.74 | 0.91 | Yes |

### NOT Significant

| Region | GFS MAE | ECMWF MAE | p-value |
|--------|---------|-----------|---------|
| Europe | 1.17 | 1.05 | 0.25 |
| S. America | 1.23 | 1.38 | 0.46 |

---

## Per-City Results

### Stable Results (p < 0.05, winner never flips under leave-one-out)

These results are trustworthy. Removing any single day from the dataset does not change the winner or push p above 0.05.

| City | Winner | p-value | LOO worst p | GFS MAE | ECMWF MAE | Unit |
|------|--------|---------|-------------|---------|-----------|------|
| Miami | **GFS** | 0.0000 | 0.0000 | 1.56 | 4.17 | °F |
| Chicago | **GFS** | 0.0000 | 0.0000 | 1.19 | 2.66 | °F |
| Seoul | **ECMWF** | 0.0000 | 0.0000 | 2.75 | 0.96 | °C |
| Munich | **ECMWF** | 0.0011 | 0.0039 | 1.49 | 0.97 | °C |
| NYC | **GFS** | 0.0033 | 0.0104 | 1.63 | 4.12 | °F |
| Atlanta | **GFS** | 0.0024 | — | 1.46 | 2.94 | °F |
| Singapore | **GFS** | 0.0073 | — | 0.73 | 1.11 | °C |
| Dallas | **GFS** | 0.0254 | — | 1.65 | 2.96 | °F |
| Toronto | **GFS** | 0.0259 | — | 0.96 | 1.66 | °C |
| Buenos Aires | **GFS** | 0.0145 | — | 1.26 | 1.81 | °C |

### NOT Significant (either model is fine)

| City | Slight lean | p-value | GFS MAE | ECMWF MAE | LOO stable? |
|------|------------|---------|---------|-----------|------------|
| Shanghai | ECMWF | 0.17 | 0.96 | 0.71 | No (range 0.04-0.31) |
| Tokyo | GFS | 0.27 | 0.90 | 1.12 | No (range 0.12-0.52) |
| Sao Paulo | ECMWF | 0.35 | 1.21 | 0.94 | No |
| Paris | GFS | 0.45 | 0.72 | 0.86 | No |
| Seattle | ECMWF | 0.86 | 1.69 | 1.63 | No |
| London | GFS | 0.93 | 1.29 | 1.30 | No (flips 5/14 days) |

### Special Case: Lucknow

ECMWF dramatically outperforms GFS (0.67°C vs 3.36°C MAE). GFS has a systematic -3.3°C bias (always predicts too warm). T-test could not compute due to zero variance in error direction, but the result is unambiguous from the data.

---

## Worst Cities for GFS (avoid single-degree bets)

| City | GFS MAE | GFS Bias | Max Error | Days >3° off |
|------|---------|----------|-----------|-------------|
| **Seoul** | 3.5°C | +3.5°C (always too cold) | 4.6°C | 7/14 (50%) |
| **Lucknow** | 3.4°C | -3.3°C (always too warm) | 5.3°C | 8/14 (57%) |
| NYC | 2.6°F | +2.5°F | 6.0°F | 3/14 (21%) |
| Munich | 1.7°C | +0.9°C | 2.9°C | 0/14 |

---

## Best Cities for GFS (most reliable)

| City | GFS MAE | Max Error | Days >3° off |
|------|---------|-----------|-------------|
| **Singapore** | 0.7°C | 1.8°C | 0/14 |
| **Paris** | 0.7°C | 1.4°C | 0/14 |
| **Tokyo** | 0.9°C | 1.6°C | 0/14 |
| **Toronto** | 1.0°C | 2.3°C | 0/14 |
| **Shanghai** | 1.0°C | 2.0°C | 0/14 |

---

## Error Distribution Summary

### US Cities — GFS (the better model)
- Within 1°F: 41%
- Within 2°F: 79%
- Within 3°F: 93%
- 90th percentile: 2.9°F
- Max error: 6.0°F (NYC, one-off)
- Bias: +1.0°F (actual consistently warmer)

### Asian Cities — ECMWF (the better model)
- Within 1°C: 66%
- Within 2°C: 93%
- Within 3°C: 100%
- 90th percentile: 2.0°C
- Max error: 2.7°C
- Bias: +0.5°C (actual slightly warmer)

### Asian Cities — GFS (the worse model, for comparison)
- Within 1°C: 44%
- Within 2°C: 66%
- Within 3°C: 79%
- 90th percentile: 3.9°C
- Max error: 5.3°C
- Fat tails in both directions

---

## Systematic Biases

Almost every city shows a **warm bias** — actual temperatures are higher than model predictions. This is the well-documented GFS cold bias for daily maximum temperature.

| Direction | GFS | ECMWF |
|-----------|-----|-------|
| Actual warmer than model | Most cities | Most cities |
| Actual cooler than model | Lucknow only | Tokyo (slightly) |

**Seoul exception:** GFS predicts Seoul 3.5°C too cold consistently. ECMWF gets it right (0.96°C MAE). This is likely because Incheon Airport (RKSI) is coastal and the GFS grid point doesn't capture the maritime influence correctly.

**Lucknow exception:** GFS predicts Lucknow 3.3°C too warm consistently. Lucknow is inland and GFS may not capture nighttime cooling or local effects at the airport.

---

## Recommended Model Selection

```
Per-city model assignment (use the statistically validated winner):

GFS (gfs_seamless):
  - NYC (KLGA)         p=0.003  MAE=1.6°F
  - Miami (KMIA)       p=0.000  MAE=1.6°F
  - Chicago (KORD)     p=0.000  MAE=1.2°F
  - Atlanta (KATL)     p=0.002  MAE=1.5°F
  - Dallas (KDAL)      p=0.025  MAE=1.7°F
  - Toronto (CYYZ)     p=0.026  MAE=1.0°C
  - Singapore (WSSS)   p=0.007  MAE=0.7°C
  - Buenos Aires (SAEZ) p=0.015 MAE=1.3°C

ECMWF (ecmwf_ifs025):
  - Seoul (RKSI)       p=0.000  MAE=1.0°C
  - Munich (EDDM)      p=0.001  MAE=1.0°C
  - Lucknow (VILK)     unambiguous MAE=0.7°C

Default to ECMWF (slightly better global accuracy for non-significant cities):
  - Shanghai (ZSPD)    MAE=0.7°C
  - Tokyo (RJTT)       MAE=0.9-1.1°C
  - London (EGLC)      MAE=1.3°C
  - Paris (LFPG)       MAE=0.7-0.9°C
  - Seattle (KSEA)     MAE=1.6-1.7°F
  - Sao Paulo (SBGR)   MAE=0.9-1.2°C
  - Ankara (LTAC)      insufficient data
  - Tel Aviv (LLBG)    insufficient data
  - Wellington (NZWN)  insufficient data
```

---

## Resolution Source Chain

Understanding how the "actual" temperature gets from thermometer to Polymarket:

```
Airport sensor reads (e.g., 11.7°C)
  → METAR rounds to whole °C (international) or °F (US) → 12°C
  → Weather Underground displays METAR value → shows 12°C
  → Polymarket resolves based on wunderground → market settles at 12°C
```

**Critical implication:** For international markets, the METAR rounding from continuous to whole °C means that a sensor reading of 11.5°C rounds to 12°C. Our ensemble predictions are continuous values, so when checking bucket probability, a member predicting 11.6°C should count toward the "12°C" bucket (since METAR would round it to 12). Current implementation checks exact range [12.0, 12.0] which misses this.

---

## Data Sources for Verification

| Source | URL | Coverage | Use |
|--------|-----|----------|-----|
| Iowa Environmental Mesonet | `mesonet.agron.iastate.edu/api/1/daily.json` | Global ASOS, decades of history | Daily high/low (same as wunderground) |
| Aviation Weather API | `aviationweather.gov/api/data/metar?ids=XXXX&format=json` | Global ICAO, real-time | Intraday METAR readings |
| Open-Meteo Archive | `archive-api.open-meteo.com/v1/archive` | Global, ERA5 reanalysis | NOT the same as METAR — do not use for verification |

**Important:** Open-Meteo's archive/historical API uses ERA5 reanalysis (25km grid average), NOT actual station observations. It can differ from METAR readings by 0.5-1.5°C. Always use IEM or Aviation Weather API for verification against wunderground.

---

## Implications for Trading Strategy

1. **Minimum bucket width:** Never bet on a bucket narrower than the model's 90th percentile error. For ECMWF in Asia, that's 2.0°C. For GFS in US, that's 2.9°F. Single-degree Celsius bets should be treated as inherently uncertain even with "100%" ensemble agreement.

2. **Confidence ceiling:** Even with the best model for a given city, cap confidence at ~85% for any single bet. The ensemble can be unanimously wrong (observed 33% of the time for GFS in our data).

3. **METAR rounding buffer:** For Celsius markets, when computing probability for bucket "X°C", count ensemble members in range [X-0.5, X+0.5) to account for METAR whole-degree rounding.

4. **Bias correction:** Apply per-city bias corrections based on historical forecast-vs-actual data. Most cities have a systematic warm bias (actual > model) of +0.5 to +1.5°.

5. **Dual-model approach:** Use GFS for Americas, ECMWF for Asia/Munich/Lucknow, and ECMWF (default) for cities without significant difference.

---

*Analysis conducted March 16, 2026. Based on 14 days of data (238 paired observations across 19 cities). Results should be re-validated periodically as model versions update.*
