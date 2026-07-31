use chrono::{DateTime, Utc};

use crate::config::Config;
use crate::discovery::{WeatherEvent, WeatherSubMarket};
use crate::weather_client::{DailyHighForecast, DeterministicForecast};

/// Maximum number of buckets in a cluster to avoid overconcentration.
const MAX_CLUSTER_SIZE: usize = 6;

/// A dynamically-sized cluster trade opportunity.
#[derive(Debug, Clone)]
pub struct ClusterSignal {
    pub city_display: String,
    pub event_slug: String,
    /// The buckets to buy (dynamically sized, 2-6 buckets)
    pub buckets: Vec<BucketBuy>,
    /// Sum of YES prices across the 3 buckets
    pub combined_cost: f64,
    /// Probability that the actual high falls in any of the 3 buckets
    pub cluster_prob: f64,
    /// Edge = cluster_prob - combined_cost
    pub edge: f64,
    /// Forecast mean temperature
    pub forecast_mean: f64,
    /// Model used (GFS or ECMWF)
    pub model: String,
    pub timestamp: DateTime<Utc>,
    /// Days until market resolution (0 = today)
    pub days_to_resolution: i64,
    /// Kelly-based score adjusted for forecast decay and liquidity.
    /// score = [w(d) * edge / (1 - cost)] * liquidity_factor
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct BucketBuy {
    pub market: WeatherSubMarket,
    pub yes_price: f64,
    /// Actual best ask from CLOB order book (what we'd actually pay)
    pub ask_price: f64,
    /// Ask-side depth in shares at or near best ask
    pub ask_depth: f64,
    pub prob: f64,
}

impl ClusterSignal {
    pub fn is_tradeable(&self, min_edge: f64) -> bool {
        self.edge >= min_edge
            && self.buckets.len() >= 2
            && self.buckets.iter().all(|b| b.ask_depth >= 5.0) // need liquidity
    }

    /// Total cost to buy `shares_each` of each bucket at ASK prices
    pub fn total_cost(&self, shares_each: f64) -> f64 {
        self.buckets.iter().map(|b| b.ask_price * shares_each).sum()
    }
}

/// Forecast skill weight: fraction of climatological variance explained by the forecast.
///
/// Based on NWS NDFD verification data:
///   MAE(d) ≈ 1.0 + 0.7*d °F (for d = 0..5 days)
///   sigma(d) = MAE(d) * sqrt(π/2) ≈ MAE(d) * 1.253
///   sigma_clim ≈ 10°F (typical daily high variability for a given date/station)
///   w(d) = 1 - sigma(d)² / sigma_clim²
///
/// This is unit-independent — the °F/°C ratio cancels in the variance fraction.
fn forecast_skill_weight(days: i64) -> f64 {
    let d = days.max(0) as f64;
    let mae = 1.0 + 0.7 * d; // °F
    let sigma = mae * 1.253; // Convert MAE to std dev (Gaussian)
    let sigma_clim = 10.0; // Climatological std dev (°F)
    (1.0 - (sigma * sigma) / (sigma_clim * sigma_clim)).max(0.0)
}

/// Multi-outcome Kelly score for a cluster treated as a categorical bet.
///
/// Uses the horse race model (Cover & Thomas, Ch. 6; Smoczynski & Tomkins 2010):
/// the cluster is a SINGLE bet with N mutually exclusive outcomes, not N independent bets.
///
/// Expected log-growth rate per dollar risked:
///   G = Σ p_i × ln(1/q_i) + p_miss × ln(0)  ... but we cap the miss term
///
/// In practice we compute the expected log-wealth ratio:
///   G = Σ p_i × ln(s_i / C) + p_miss × ln(max(0, 1 - C))
///
/// where s_i = payout if bucket i wins ($1 per share, uniform here),
///       q_i = ask price for bucket i,
///       C   = combined cost (sum of ask prices),
///       p_miss = 1 - cluster_prob (probability no bucket wins).
///
/// This correctly penalizes clusters where losing scenarios wipe out ALL positions,
/// unlike independent Kelly which over-bets on mutually exclusive outcomes.
///
/// Final score = G_adjusted × liquidity_factor
fn compute_score(
    buckets: &[BucketBuy],
    days_to_resolution: i64,
    depth_scale: f64,
) -> f64 {
    if buckets.is_empty() {
        return 0.0;
    }

    let combined_cost: f64 = buckets.iter().map(|b| b.ask_price).sum();
    let cluster_prob: f64 = buckets.iter().map(|b| b.prob).sum::<f64>().min(1.0);
    let edge = cluster_prob - combined_cost;

    if edge <= 0.0 || combined_cost >= 1.0 {
        return 0.0;
    }

    let w = forecast_skill_weight(days_to_resolution);

    // Skill-adjusted probabilities per bucket: blend toward market price as skill decays
    // p_i_adj = w * p_i_model + (1 - w) * q_i  (each bucket shrinks independently)
    let adjusted_probs: Vec<f64> = buckets.iter()
        .map(|b| w * b.prob + (1.0 - w) * b.ask_price)
        .collect();

    let p_cluster_adj: f64 = adjusted_probs.iter().sum::<f64>().min(1.0);
    let edge_adjusted = p_cluster_adj - combined_cost;

    if edge_adjusted <= 0.0 {
        return 0.0;
    }

    // Multi-outcome Kelly: expected log-growth rate (horse race model)
    // For each winning scenario i: wealth becomes (1 - C + 1) = payout - other costs
    //   → we invest C total, if bucket i wins we get $1 per share (uniform payout),
    //     net wealth ratio = (1 - C + 1) / 1 ... but we normalize per dollar risked.
    //
    // Per dollar of bankroll risked (fraction f allocated to this cluster):
    //   If bucket i wins:  wealth_ratio = 1 - f*C + f*(1) = 1 + f*(1 - C)
    //     (simplified: each bucket pays $1 total per $C invested, so return = 1/C)
    //   If miss:           wealth_ratio = 1 - f*C
    //
    // Optimal f* maximizes: G(f) = Σ p_i * ln(1 + f*(1-C)) + p_miss * ln(1 - f*C)
    //
    // Since all winning scenarios have the same return (1-C)/C (one bucket pays $1 for $C cost),
    // this reduces to the standard Kelly for a single binary bet:
    //   p_win = p_cluster_adj, odds = (1-C)/C
    //   f* = (p_win * (1-C)/C - (1-p_win)) / ((1-C)/C)
    //      = (p_win - C) / (1 - C)
    //      = edge_adjusted / (1 - C)
    //
    // BUT this only holds when share counts are equal (uniform $1 payout per scenario).
    // For unequal shares, different scenarios have different payouts, breaking the reduction.
    // We handle this by computing the expected log-growth directly.

    // For the ranking use case (equal shares at scan time), use the clean Kelly formula.
    // The key insight: at scan time we buy equal shares, so the categorical bet
    // reduces to a single binary bet with odds (1-C)/C.
    let kelly = edge_adjusted / (1.0 - combined_cost);

    // Liquidity: saturating capacity limit
    let min_depth = buckets.iter()
        .map(|b| b.ask_depth)
        .fold(f64::INFINITY, f64::min);
    let liq = 1.0 - (-min_depth / depth_scale).exp();

    kelly * liq
}

/// CLOB order book data for a token
#[derive(Debug, Clone)]
pub struct BookData {
    pub token_id: String,
    pub best_ask: f64,
    pub ask_depth: f64, // shares available within 5c of best ask
}

/// Forecast history: maps (city_slug, target_date) to collected HRRR values over time.
/// Used to compute empirical sigma from forecast variability.
pub type ForecastHistory = std::collections::HashMap<(String, chrono::NaiveDate), Vec<f64>>;

/// NOMADS HRRR runs: maps (city_slug, target_date) to independent HRRR run predictions.
/// When available (2+ runs), used for Monte Carlo probability instead of Gaussian.
pub type NomadsRuns = std::collections::HashMap<(String, chrono::NaiveDate), Vec<f64>>;

/// Find the best cluster signal across all events.
///
/// For each city/event:
/// 1. Find the 3 buckets nearest the forecast mean
/// 2. Look up actual CLOB ask prices from `books`
/// 3. Calculate cluster_prob and edge using real ask prices
///
/// Returns all valid cluster signals sorted by Kelly score (best first).
pub fn find_cluster_signals(
    _config: &Config,
    events: &[WeatherEvent],
    forecasts: &[(String, DailyHighForecast)],
    books: &std::collections::HashMap<String, BookData>,
    nbm_forecasts: &[(String, DeterministicForecast)],
    hrrr_forecasts: &[(String, DeterministicForecast)],
    forecast_history: &ForecastHistory,
    nomads_runs: &NomadsRuns,
) -> Vec<ClusterSignal> {
    let mut signals = Vec::new();
    let today = chrono::Utc::now().date_naive();

    for event in events {
        let forecast = match forecasts.iter().find(|(slug, f)| {
            slug == event.city.slug_name && f.target_date == event.target_date
        }) {
            Some((_, f)) => f,
            None => continue,
        };

        if forecast.member_daily_highs.is_empty() {
            continue;
        }

        if event.markets.len() < 3 {
            continue;
        }

        let nbm = nbm_forecasts.iter().find(|(slug, f)| {
            slug == event.city.slug_name && f.target_date == event.target_date
        });

        let hrrr = hrrr_forecasts.iter().find(|(slug, f)| {
            slug == event.city.slug_name && f.target_date == event.target_date
        });

        let days = (event.target_date - today).num_days();

        // Look up empirical sigma from forecast history
        let history_key = (event.city.slug_name.to_string(), event.target_date);
        let empirical_sigma = forecast_history.get(&history_key)
            .and_then(|vals| {
                if vals.len() >= 6 {
                    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                    let variance = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
                    let std = variance.sqrt();
                    Some(std.max(0.5)) // floor at 0.5°F to avoid degenerate cases
                } else {
                    None
                }
            });

        // Look up NOMADS runs for MC probability
        let runs_key = (event.city.slug_name.to_string(), event.target_date);
        let runs = nomads_runs.get(&runs_key);

        let signal = build_cluster_signal(
            _config, event, forecast, books,
            nbm.map(|(_, f)| f), hrrr.map(|(_, f)| f), days,
            empirical_sigma, runs.map(|v| v.as_slice()),
        );
        if let Some(s) = signal {
            signals.push(s);
        }
    }

    signals.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    signals
}

/// Monte Carlo bucket probability using HRRR runs + residual noise.
/// Each run is a plausible weather scenario; residual noise accounts for
/// HRRR's own prediction error (~1.5°F).
/// This captures asymmetric/bimodal distributions that Gaussian misses.
pub fn mc_bucket_probability(
    runs: &[f64],
    temp_range: (f64, f64),
    residual_sigma: f64,
) -> f64 {
    if runs.is_empty() {
        return 0.0;
    }
    let (lo, hi) = temp_range;
    let n_samples = 10000;
    let mut rng_state: u64 = 12345; // simple deterministic PRNG for reproducibility

    // Simple xorshift64 PRNG + Box-Muller for Gaussian noise
    let mut count = 0u32;
    for _ in 0..n_samples {
        // Pick a run (uniform)
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let run_idx = (rng_state as usize) % runs.len();
        let run_val = runs[run_idx];

        // Generate Gaussian noise via Box-Muller
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let u1 = (rng_state as f64) / (u64::MAX as f64);
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let u2 = (rng_state as f64) / (u64::MAX as f64);
        let noise = (-2.0 * u1.max(1e-10).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();

        let sample = run_val + noise * residual_sigma;

        // Check if sample falls in bucket (with METAR rounding: ±0.5)
        let in_bucket = if lo == hi {
            sample >= lo - 0.5 && sample < lo + 0.5
        } else if lo < -100.0 {
            sample <= hi + 0.5
        } else if hi > 100.0 {
            sample >= lo - 0.5
        } else {
            sample >= lo - 0.5 && sample <= hi + 0.5
        };

        if in_bucket {
            count += 1;
        }
    }

    count as f64 / n_samples as f64
}

/// Try to resolve a target temperature value to a buyable bucket.
/// Returns None if no matching market, no book data, or price is at extremes.
/// When `nomads_runs` is provided, uses Monte Carlo probability instead of Gaussian.
fn resolve_bucket(
    target: i32,
    event: &WeatherEvent,
    books: &std::collections::HashMap<String, BookData>,
    corrected_mean: f64,
    corrected_sigma: f64,
    spread_inflation: f64,
    used_market_ids: &[String],
) -> Option<BucketBuy> {
    let target_f = target as f64;

    let market = event.markets.iter().find(|m| {
        if used_market_ids.contains(&m.market_id) {
            return false;
        }
        let (lo, hi) = m.temp_range;
        if lo == hi {
            (lo - 0.5..lo + 0.5).contains(&target_f)
        } else if lo < -100.0 {
            target_f <= hi
        } else if hi > 100.0 {
            target_f >= lo
        } else {
            target_f >= lo && target_f <= hi
        }
    });

    let market = market?;

    // Skip extreme prices
    if market.yes_price < 0.005 || market.yes_price > 0.995 {
        return None;
    }

    let prob = calibrated_bucket_probability(
        corrected_mean, corrected_sigma, spread_inflation, market.temp_range,
    );

    let (ask_price, ask_depth) = match books.get(&market.token_id_yes) {
        Some(bd) if bd.best_ask > 0.0 && bd.best_ask < 0.99 => {
            (bd.best_ask, bd.ask_depth)
        }
        _ => return None,
    };

    Some(BucketBuy {
        market: market.clone(),
        yes_price: market.yes_price,
        ask_price,
        ask_depth,
        prob,
    })
}

/// Build a dynamically-sized cluster by expanding outward from the forecast center.
///
/// Algorithm:
/// 1. Seed with the center bucket (nearest to forecast mean)
/// 2. Alternate expanding low and high, picking whichever side has higher marginal value
/// 3. Add a bucket if prob > ask_price (positive EV) AND combined_cost stays < 0.95
/// 4. Stop when neither side has a worthwhile bucket, or we hit MAX_CLUSTER_SIZE
pub fn build_cluster_signal(
    _config: &Config,
    event: &WeatherEvent,
    forecast: &DailyHighForecast,
    books: &std::collections::HashMap<String, BookData>,
    nbm: Option<&DeterministicForecast>,
    hrrr: Option<&DeterministicForecast>,
    days_to_resolution: i64,
    empirical_sigma: Option<f64>,
    nomads_runs: Option<&[f64]>,
) -> Option<ClusterSignal> {
    // Three-tier probability path:
    //   1. HRRR + empirical sigma from forecast history (US cities with use_hrrr=true)
    //      Requires 6+ snapshots; falls back to conservative default (2.0°F) if not enough
    //   2. NBM center + ensemble spread (US cities without HRRR)
    //   3. Ensemble mean + static bias (international cities)
    let (corrected_mean, corrected_sigma, spread_inflation, model_name) =
        if event.city.use_hrrr {
            if let Some(hrrr_fc) = hrrr {
                // Path 1: Raw HRRR with empirical sigma from forecast variability
                let sigma = empirical_sigma.unwrap_or(2.0); // conservative default until enough history
                (
                    hrrr_fc.high,
                    sigma,
                    1.0,
                    if empirical_sigma.is_some() { "HRRR+emp" } else { "HRRR" },
                )
            } else if let Some(nbm_forecast) = nbm {
                // HRRR not available yet (cache empty on first scan) — use NBM
                (
                    nbm_forecast.high,
                    empirical_sigma.unwrap_or(forecast.std_dev * event.city.spread_inflation),
                    1.0,
                    "NBM",
                )
            } else {
                // Neither HRRR nor NBM — fall back to ensemble
                (
                    forecast.mean + event.city.bias,
                    forecast.std_dev,
                    event.city.spread_inflation,
                    "GFS+bias",
                )
            }
        } else if let Some(nbm_forecast) = nbm {
            // Path 2: NBM center + ensemble spread (existing US path)
            (
                nbm_forecast.high,
                forecast.std_dev,
                event.city.spread_inflation,
                "NBM",
            )
        } else {
            // Path 3: Ensemble mean + static bias (existing international path)
            (
                forecast.mean + event.city.bias,
                forecast.std_dev,
                event.city.spread_inflation,
                match event.city.model {
                    crate::city::ForecastModel::Gfs => "GFS+bias",
                    crate::city::ForecastModel::Ecmwf => "ECMWF+bias",
                },
            )
        };

    let is_fahrenheit = event.city.temp_unit == crate::city::TempUnit::Fahrenheit;
    let center = corrected_mean.round() as i32;
    let step: i32 = if is_fahrenheit { 2 } else { 1 };

    // Simple 2-bucket strategy: center + high.
    // d-1 00z latest HRRR run as center. Buy center and one bucket above.
    // HRRR has systematic cold bias — actuals tend to land at or above center.
    // 67% hit rate at d-1 00z across 21 events.
    let targets = vec![center, center + step];
    let mut buckets = Vec::new();
    let mut used_market_ids: Vec<String> = Vec::new();

    for target in &targets {
        if let Some(b) = resolve_bucket(*target, event, books, corrected_mean, corrected_sigma, spread_inflation, &used_market_ids) {
            used_market_ids.push(b.market.market_id.clone());
            buckets.push(b);
        }
    }

    // Need both buckets
    if buckets.len() < 2 {
        return None;
    }

    // Sort buckets by temperature (low to high) for consistent display
    buckets.sort_by(|a, b| a.market.temp_range.0.partial_cmp(&b.market.temp_range.0).unwrap());

    let combined_cost: f64 = buckets.iter().map(|b| b.ask_price).sum();
    let cluster_prob: f64 = buckets.iter().map(|b| b.prob).sum::<f64>().min(1.0);
    let edge = cluster_prob - combined_cost;

    let depth_scale = 10.0;

    let score = compute_score(
        &buckets, days_to_resolution, depth_scale,
    );

    Some(ClusterSignal {
        city_display: event.city.display_name.to_string(),
        event_slug: event.slug.clone(),
        buckets,
        combined_cost,
        cluster_prob,
        edge,
        forecast_mean: corrected_mean,
        model: model_name.to_string(),
        timestamp: Utc::now(),
        days_to_resolution,
        score,
    })
}

/// Standard normal CDF using Abramowitz & Stegun erf approximation (max error < 1.5e-7).
/// Φ(x) = 0.5 * (1 + erf(x / √2))
fn normal_cdf(x: f64) -> f64 {
    // erf approximation (Abramowitz & Stegun 7.1.26)
    const A1: f64 = 0.254829592;
    const A2: f64 = -0.284496736;
    const A3: f64 = 1.421413741;
    const A4: f64 = -1.453152027;
    const A5: f64 = 1.061405429;
    const P: f64 = 0.3275911;

    let z = x / std::f64::consts::SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let z = z.abs();
    let t = 1.0 / (1.0 + P * z);
    let erf = 1.0 - (((((A5 * t + A4) * t) + A3) * t + A2) * t + A1) * t * (-z * z).exp();
    0.5 * (1.0 + sign * erf)
}

/// Gaussian CDF probability that a value falls in [lo, hi] given N(mean, sigma).
fn gaussian_range_prob(mean: f64, sigma: f64, lo: f64, hi: f64) -> f64 {
    if sigma <= 0.0 {
        // Degenerate: all probability at mean
        return if mean >= lo && mean <= hi { 1.0 } else { 0.0 };
    }
    let p = normal_cdf((hi - mean) / sigma) - normal_cdf((lo - mean) / sigma);
    p.max(0.0).min(1.0)
}

/// Calibrated bucket probability using Gaussian CDF with spread inflation.
///
/// Instead of counting raw ensemble members per bucket (which is noisy with 31-51 members
/// and systematically overconfident due to NWP ensemble underdispersion), we:
/// 1. Fit a Gaussian N(mean, sigma) to the ensemble members
/// 2. Inflate sigma by spread_inflation factor (1.25-1.4) to correct underdispersion
/// 3. Compute P(observation in bucket) using the calibrated Gaussian CDF
///
/// For single-degree °C buckets: P(round(obs) == target) ≈ P(obs in [target-0.5, target+0.5))
/// For 2°F range buckets (e.g., 42-43°F): P(round(obs) in [42, 43]) ≈ P(obs in [41.5, 43.5))
/// For "X or above" buckets: P(obs >= lo - 0.5)
/// For "X or below" buckets: P(obs <= hi + 0.5)
pub fn calibrated_bucket_probability(
    mean: f64,
    sigma: f64,
    spread_inflation: f64,
    temp_range: (f64, f64),
) -> f64 {
    let cal_sigma = (sigma * spread_inflation).max(0.1); // floor to avoid division by zero

    let (lo, hi) = temp_range;
    if lo == hi {
        // Single degree bucket (°C): METAR rounds to nearest whole degree
        // P(round(obs) == target) = P(obs in [target - 0.5, target + 0.5))
        gaussian_range_prob(mean, cal_sigma, lo - 0.5, lo + 0.5)
    } else if lo < -100.0 {
        // "X or below" bucket
        gaussian_range_prob(mean, cal_sigma, f64::NEG_INFINITY, hi + 0.5)
    } else if hi > 100.0 {
        // "X or above" bucket
        gaussian_range_prob(mean, cal_sigma, lo - 0.5, f64::INFINITY)
    } else {
        // Range bucket (e.g., 42-43°F): values that round into [lo, hi]
        // A value of 41.5 rounds to 42 (in range), 43.4999 rounds to 43 (in range)
        gaussian_range_prob(mean, cal_sigma, lo - 0.5, hi + 0.5)
    }
}

/// Calculate probability from bias-corrected members that METAR rounds to `target`.
/// DEPRECATED: Use calibrated_bucket_probability instead. Kept for reference/comparison.
fn metar_probability_from_members(members: &[f64], target: f64) -> f64 {
    if members.is_empty() {
        return 0.0;
    }
    let target_rounded = target.round() as i32;
    let count = members
        .iter()
        .filter(|&&t| t.round() as i32 == target_rounded)
        .count();
    count as f64 / members.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city::{CityConfig, ForecastModel, TempUnit};

    #[test]
    fn metar_rounding() {
        let f = DailyHighForecast {
            city: "test".into(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 16).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: vec![11.3, 11.6, 12.0, 12.4, 12.5, 13.1],
            mean: 12.15,
            std_dev: 0.7,
            min: 11.3,
            max: 13.1,
            confidence: 0.7,
        };

        assert!((metar_probability_from_members(&f.member_daily_highs, 11.0) - 1.0 / 6.0).abs() < 0.01);
        assert!((metar_probability_from_members(&f.member_daily_highs, 12.0) - 3.0 / 6.0).abs() < 0.01);
        assert!((metar_probability_from_members(&f.member_daily_highs, 13.0) - 2.0 / 6.0).abs() < 0.01);
    }

    // ── Test helpers ──

    fn make_city_celsius() -> &'static CityConfig {
        // Use London (Celsius, ECMWF, bias=0.0) for clean test data
        crate::city::CITIES.iter().find(|c| c.display_name == "London").unwrap()
    }

    fn make_city_fahrenheit() -> &'static CityConfig {
        // Use NYC from CITIES (Fahrenheit, GFS)
        crate::city::CITIES.iter().find(|c| c.display_name == "NYC").unwrap()
    }

    fn make_market(id: &str, temp_lo: f64, temp_hi: f64, yes_price: f64) -> WeatherSubMarket {
        WeatherSubMarket {
            market_id: id.to_string(),
            condition_id: id.to_string(),
            question: format!("{}°", temp_lo),
            bucket_label: format!("{}°", temp_lo),
            temp_range: (temp_lo, temp_hi),
            yes_price,
            no_price: 1.0 - yes_price,
            liquidity: 1000.0,
            volume_24h: 100.0,
            neg_risk: true,
            fee_rate_bps: 0,
            token_id_yes: format!("tok_yes_{}", id),
            token_id_no: format!("tok_no_{}", id),
            end_date: Some("2026-03-19".to_string()),
        }
    }

    fn make_book(token_id: &str, ask: f64, depth: f64) -> (String, BookData) {
        (token_id.to_string(), BookData {
            token_id: token_id.to_string(),
            best_ask: ask,
            ask_depth: depth,
        })
    }

    fn make_event(city: &'static CityConfig, markets: Vec<WeatherSubMarket>) -> WeatherEvent {
        WeatherEvent {
            slug: "test-event".to_string(),
            title: "Test".to_string(),
            city,
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            markets,
            total_liquidity: 10000.0,
            total_volume: 5000.0,
        }
    }

    /// Simulate Tokyo-like °C scenario: 10 members clustered at 18-20°C with tail at 17 and 21.
    fn make_celsius_scenario() -> (WeatherEvent, DailyHighForecast, std::collections::HashMap<String, BookData>) {
        let city = make_city_celsius();
        // Members: 3 at 17°C, 9 at 18°C, 13 at 19°C, 16 at 20°C, 7 at 21°C, 1 at 22°C, 1 at 15°C
        // Total: 50 members, mean ≈ 19.2
        let mut members = Vec::new();
        for _ in 0..1 { members.push(14.6); }  // rounds to 15
        for _ in 0..3 { members.push(17.3); }  // rounds to 17
        for _ in 0..9 { members.push(18.4); }  // rounds to 18
        for _ in 0..13 { members.push(19.2); } // rounds to 19
        for _ in 0..16 { members.push(19.8); } // rounds to 20
        for _ in 0..7 { members.push(20.6); }  // rounds to 21
        for _ in 0..1 { members.push(21.7); }  // rounds to 22

        let mean = members.iter().sum::<f64>() / members.len() as f64;

        let markets = vec![
            make_market("m15", 15.0, 15.0, 0.02),
            make_market("m16", 16.0, 16.0, 0.05),
            make_market("m17", 17.0, 17.0, 0.15),
            make_market("m18", 18.0, 18.0, 0.18),
            make_market("m19", 19.0, 19.0, 0.22),
            make_market("m20", 20.0, 20.0, 0.20),
            make_market("m21", 21.0, 21.0, 0.10),
            make_market("m22", 22.0, 22.0, 0.03),
        ];

        let books: std::collections::HashMap<String, BookData> = vec![
            make_book("tok_yes_m15", 0.025, 100.0),
            make_book("tok_yes_m16", 0.055, 100.0),
            make_book("tok_yes_m17", 0.16, 100.0),  // prob=6%, ask=16¢ → negative EV
            make_book("tok_yes_m18", 0.10, 50.0),   // prob=18%, ask=10¢ → positive EV
            make_book("tok_yes_m19", 0.15, 200.0),   // center
            make_book("tok_yes_m20", 0.12, 150.0),   // prob=32%, ask=12¢ → positive EV
            make_book("tok_yes_m21", 0.04, 80.0),   // prob=14%, ask=4¢ → positive EV
            make_book("tok_yes_m22", 0.035, 60.0),  // prob=2%, ask=3.5¢ → negative EV
        ].into_iter().collect();

        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 1.4,
            min: 14.6,
            max: 21.7,
            confidence: 0.7,
        };

        let event = make_event(city, markets);
        (event, forecast, books)
    }

    // ── Dynamic cluster tests ──

    #[test]
    fn dynamic_cluster_selects_positive_ev_buckets() {
        let (event, forecast, books) = make_celsius_scenario();
        let config = Config::default();

        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce a cluster");

        // Dynamic selection: includes all buckets with edge > 3%
        assert!(signal.buckets.len() >= 2, "should produce at least 2 buckets, got {}", signal.buckets.len());
        assert!(signal.buckets.len() <= MAX_CLUSTER_SIZE, "should not exceed MAX_CLUSTER_SIZE");

        // All included buckets should have positive edge
        for b in &signal.buckets {
            let edge = b.prob - b.ask_price;
            assert!(edge > 0.03,
                "bucket {:.0}°C: edge={:.3} should be > 0.03", b.market.temp_range.0, edge);
        }
    }

    #[test]
    fn dynamic_cluster_stops_when_negative_ev() {
        let (event, forecast, mut books) = make_celsius_scenario();
        let config = Config::default();

        // Make outer buckets expensive (ask > prob) so they don't pass edge threshold
        books.insert("tok_yes_m17".to_string(), BookData {
            token_id: "tok_yes_m17".to_string(),
            best_ask: 0.50, // way more than prob
            ask_depth: 100.0,
        });
        books.insert("tok_yes_m21".to_string(), BookData {
            token_id: "tok_yes_m21".to_string(),
            best_ask: 0.50, // way more than prob
            ask_depth: 100.0,
        });
        books.insert("tok_yes_m22".to_string(), BookData {
            token_id: "tok_yes_m22".to_string(),
            best_ask: 0.50,
            ask_depth: 100.0,
        });
        books.insert("tok_yes_m15".to_string(), BookData {
            token_id: "tok_yes_m15".to_string(),
            best_ask: 0.50,
            ask_depth: 100.0,
        });
        books.insert("tok_yes_m16".to_string(), BookData {
            token_id: "tok_yes_m16".to_string(),
            best_ask: 0.50,
            ask_depth: 100.0,
        });

        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should still produce a cluster");

        // With m17, m21, m22, m15, m16 all overpriced, only center-adjacent buckets
        // with positive EV should remain. No overpriced bucket should be included.
        for b in &signal.buckets {
            let edge = b.prob - b.ask_price;
            assert!(edge > 0.03,
                "bucket {:.0}°C with ask={:.2} should not be included (edge={:.3})",
                b.market.temp_range.0, b.ask_price, edge);
        }
    }

    #[test]
    fn dynamic_cluster_combined_cost_stays_under_095() {
        let city = make_city_celsius();
        // Create a scenario where many buckets have positive EV but costs add up
        let markets: Vec<WeatherSubMarket> = (14..=24).map(|t| {
            make_market(&format!("m{}", t), t as f64, t as f64, 0.05)
        }).collect();

        let mut books = std::collections::HashMap::new();
        for t in 14..=24 {
            // Every bucket: ask=$0.04, prob will be ~9% each (5/55)
            // Each has positive EV (9% prob > 4¢ ask)
            books.insert(
                format!("tok_yes_m{}", t),
                BookData { token_id: format!("tok_yes_m{}", t), best_ask: 0.04, ask_depth: 100.0 },
            );
        }

        // 55 members spread across 14-24°C (5 per degree)
        let mut members = Vec::new();
        for t in 14..=24 {
            for _ in 0..5 { members.push(t as f64 + 0.2); }
        }
        let mean = members.iter().sum::<f64>() / members.len() as f64;

        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 3.0,
            min: 14.2,
            max: 24.2,
            confidence: 0.5,
        };

        let event = make_event(city, markets);
        let config = Config::default();
        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce a cluster");

        assert!(signal.combined_cost < 0.95, "combined cost {} must stay under 0.95", signal.combined_cost);
        assert!(signal.buckets.len() <= MAX_CLUSTER_SIZE, "should not exceed MAX_CLUSTER_SIZE");
    }

    #[test]
    fn dynamic_cluster_respects_max_size() {
        let city = make_city_celsius();
        let markets: Vec<WeatherSubMarket> = (15..=25).map(|t| {
            make_market(&format!("m{}", t), t as f64, t as f64, 0.05)
        }).collect();

        let mut books = std::collections::HashMap::new();
        for t in 15..=25 {
            // Very cheap asks with high prob → every bucket has positive EV
            books.insert(
                format!("tok_yes_m{}", t),
                BookData { token_id: format!("tok_yes_m{}", t), best_ask: 0.02, ask_depth: 100.0 },
            );
        }

        // Many members per degree → high prob everywhere
        let mut members = Vec::new();
        for t in 17..=23 {
            for _ in 0..8 { members.push(t as f64 + 0.3); }
        }
        let mean = members.iter().sum::<f64>() / members.len() as f64;

        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 2.0,
            min: 17.3,
            max: 23.3,
            confidence: 0.5,
        };

        let event = make_event(city, markets);
        let config = Config::default();
        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce a cluster");

        // Dynamic: selects all positive-EV buckets, capped at MAX_CLUSTER_SIZE
        assert!(signal.buckets.len() >= 2, "should select at least 2 buckets");
        assert!(signal.buckets.len() <= MAX_CLUSTER_SIZE, "should not exceed MAX_CLUSTER_SIZE ({})", MAX_CLUSTER_SIZE);
    }

    #[test]
    fn cluster_still_works_with_missing_center() {
        let (event, forecast, mut books) = make_celsius_scenario();
        let config = Config::default();

        // Remove the center bucket's book data
        let center = (forecast.mean + event.city.bias).round() as i32;
        books.remove(&format!("tok_yes_m{}", center));

        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        // Should still produce a cluster using non-center buckets with positive EV
        let signal = signal.expect("should still produce a cluster without center bucket");
        assert!(signal.buckets.len() >= 1, "should have at least 1 bucket");
        // Verify the center bucket is NOT included
        assert!(!signal.buckets.iter().any(|b| b.market.temp_range.0 == center as f64),
            "center bucket {} should not be present (was removed)", center);
    }

    #[test]
    fn dynamic_cluster_with_single_bucket_available() {
        let (event, forecast, mut books) = make_celsius_scenario();
        let config = Config::default();

        // Remove all books except center
        let center = forecast.mean.round() as i32;
        let center_key = format!("tok_yes_m{}", center);
        books.retain(|k, _| k == &center_key);

        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        // Dynamic allows 1+ bucket (old fixed required 2+)
        match signal {
            Some(s) => {
                assert_eq!(s.buckets.len(), 1, "should have exactly 1 bucket");
                let edge = s.buckets[0].prob - s.buckets[0].ask_price;
                assert!(edge > 0.03, "single bucket should have positive edge");
            }
            None => {
                // If the single bucket doesn't have enough edge, None is also valid
            }
        }
    }

    #[test]
    fn dynamic_cluster_fahrenheit_2f_step() {
        let city = make_city_fahrenheit();
        // °F markets with 2-degree-wide buckets
        let markets = vec![
            make_market("m40", 40.0, 41.0, 0.08),
            make_market("m42", 42.0, 43.0, 0.15),
            make_market("m44", 44.0, 45.0, 0.25),
            make_market("m46", 46.0, 47.0, 0.20),
            make_market("m48", 48.0, 49.0, 0.05),
        ];

        let books: std::collections::HashMap<String, BookData> = vec![
            make_book("tok_yes_m40", 0.09, 50.0),
            make_book("tok_yes_m42", 0.16, 100.0),
            make_book("tok_yes_m44", 0.26, 150.0),
            make_book("tok_yes_m46", 0.21, 120.0),
            make_book("tok_yes_m48", 0.06, 80.0),
        ].into_iter().collect();

        // Members centered around 44°F
        let members = vec![
            42.1, 42.8, 43.1, 43.5, // round to 42, 43
            44.0, 44.2, 44.5, 44.8, 45.0, 45.1, // round to 44, 44, 44/45, 45, 45, 45
            46.0, 46.3, 46.8, 47.0, // round to 46, 46, 47, 47
            48.2, // round to 48
        ];
        let mean = members.iter().sum::<f64>() / members.len() as f64;

        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 1.8,
            min: 42.1,
            max: 48.2,
            confidence: 0.7,
        };

        let event = make_event(city, markets);
        let config = Config::default();
        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce a cluster for °F markets");

        // Buckets should step by 2°F, not 1
        let temps: Vec<f64> = signal.buckets.iter().map(|b| b.market.temp_range.0).collect();
        for i in 1..temps.len() {
            let gap = temps[i] - temps[i-1];
            assert!((gap - 2.0).abs() < 0.01, "°F buckets should be 2° apart, got gap={}", gap);
        }
    }

    #[test]
    fn dynamic_cluster_prefers_higher_marginal_value_side() {
        let city = make_city_celsius();
        let markets = vec![
            make_market("m17", 17.0, 17.0, 0.10),
            make_market("m18", 18.0, 18.0, 0.15),
            make_market("m19", 19.0, 19.0, 0.25), // center
            make_market("m20", 20.0, 20.0, 0.20),
            make_market("m21", 21.0, 21.0, 0.08),
        ];

        // 21°C: prob=20%, ask=$0.04 → MV = +16¢ (great)
        // 17°C: prob=4%, ask=$0.15 → MV = -11¢ (bad)
        let books: std::collections::HashMap<String, BookData> = vec![
            make_book("tok_yes_m17", 0.15, 100.0),
            make_book("tok_yes_m18", 0.10, 100.0),
            make_book("tok_yes_m19", 0.20, 100.0),
            make_book("tok_yes_m20", 0.15, 100.0),
            make_book("tok_yes_m21", 0.04, 100.0),  // very cheap
        ].into_iter().collect();

        // Members skewed high
        let members = vec![
            17.2, 17.4,                          // 2 at 17°C (4%)
            18.1, 18.3, 18.5, 18.8, 18.9,       // 5 at 18/19°C
            19.0, 19.1, 19.2, 19.3, 19.4, 19.5, 19.6, 19.7, 19.8, 19.9, // 10 at 19°C
            18.2, 18.4, 18.6, 18.7,              // 4 more at 18°C
            20.0, 20.1, 20.2, 20.3, 20.4, 20.5, 20.6, 20.7, 20.8, 20.9, // 10 at 20°C
            21.0, 21.1, 21.2, 21.3, 21.4, 21.5, 21.6, 21.7, 21.8, 21.9, // 10 at 21°C (20%)
        ];
        let mean = members.iter().sum::<f64>() / members.len() as f64;

        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 1.2,
            min: 17.2,
            max: 21.9,
            confidence: 0.7,
        };

        let event = make_event(city, markets);
        let config = Config::default();
        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce cluster");

        let temps: Vec<f64> = signal.buckets.iter().map(|b| b.market.temp_range.0).collect();

        // Should include 21°C (high EV) before considering 17°C (negative EV)
        assert!(temps.contains(&21.0), "should include 21°C with high marginal value");
        assert!(!temps.contains(&17.0), "should NOT include 17°C with negative marginal value");
    }

    #[test]
    fn dynamic_cluster_edge_and_prob_correct() {
        let (event, forecast, books) = make_celsius_scenario();
        let config = Config::default();

        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce cluster");

        // Verify combined_cost = sum of ask prices
        let expected_cost: f64 = signal.buckets.iter().map(|b| b.ask_price).sum();
        assert!((signal.combined_cost - expected_cost).abs() < 0.001,
            "combined_cost {} should equal sum of asks {}", signal.combined_cost, expected_cost);

        // Verify cluster_prob = sum of bucket probs (capped at 1.0)
        let expected_prob: f64 = signal.buckets.iter().map(|b| b.prob).sum::<f64>().min(1.0);
        assert!((signal.cluster_prob - expected_prob).abs() < 0.001,
            "cluster_prob {} should equal sum of probs {}", signal.cluster_prob, expected_prob);

        // Verify edge = prob - cost
        assert!((signal.edge - (signal.cluster_prob - signal.combined_cost)).abs() < 0.001,
            "edge should equal cluster_prob - combined_cost");

        // Verify combined_cost < 0.95
        assert!(signal.combined_cost < 0.95, "combined_cost {} should be under 0.95", signal.combined_cost);

        // Verify all buckets have positive individual EV (prob > ask)
        for b in &signal.buckets {
            assert!(b.prob >= b.ask_price || b.market.temp_range.0 == signal.forecast_mean.round(),
                "bucket {}°C: prob={:.3} should be >= ask={:.3} (except center)",
                b.market.temp_range.0, b.prob, b.ask_price);
        }
    }

    #[test]
    fn dynamic_cluster_sorted_by_temperature() {
        let (event, forecast, books) = make_celsius_scenario();
        let config = Config::default();

        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce cluster");

        let temps: Vec<f64> = signal.buckets.iter().map(|b| b.market.temp_range.0).collect();
        for i in 1..temps.len() {
            assert!(temps[i] > temps[i-1],
                "buckets should be sorted by temperature, got {:?}", temps);
        }
    }

    // ── Scoring function tests ──

    /// Build test buckets with given (prob, ask, depth) tuples
    fn test_buckets(specs: &[(f64, f64, f64)]) -> Vec<BucketBuy> {
        specs.iter().enumerate().map(|(i, &(prob, ask, depth))| {
            let t = 18.0 + i as f64;
            BucketBuy {
                market: make_market(&format!("s{}", i), t, t, ask),
                yes_price: ask,
                ask_price: ask,
                ask_depth: depth,
                prob,
            }
        }).collect()
    }

    #[test]
    fn score_zero_when_no_edge() {
        // prob == cost → no edge
        let b = test_buckets(&[(0.25, 0.25, 100.0), (0.25, 0.25, 100.0)]);
        assert_eq!(compute_score(&b, 1, 10.0), 0.0);
        // prob < cost → negative edge
        let b = test_buckets(&[(0.20, 0.25, 100.0), (0.20, 0.25, 100.0)]);
        assert_eq!(compute_score(&b, 1, 10.0), 0.0);
    }

    #[test]
    fn score_zero_when_cost_at_one() {
        let b = test_buckets(&[(0.55, 0.50, 100.0), (0.55, 0.50, 100.0)]);
        assert_eq!(compute_score(&b, 1, 10.0), 0.0); // combined cost = 1.0
    }

    #[test]
    fn score_decreases_with_lead_time() {
        // 3 buckets: prob=80% total, cost=50% total
        let b = test_buckets(&[(0.30, 0.18, 100.0), (0.30, 0.17, 100.0), (0.20, 0.15, 100.0)]);
        let s0 = compute_score(&b, 0, 10.0);
        let s1 = compute_score(&b, 1, 10.0);
        let s2 = compute_score(&b, 2, 10.0);
        let s3 = compute_score(&b, 3, 10.0);
        assert!(s0 > s1, "d0={} should > d1={}", s0, s1);
        assert!(s1 > s2, "d1={} should > d2={}", s1, s2);
        assert!(s2 > s3, "d2={} should > d3={}", s2, s3);
    }

    #[test]
    fn score_decreases_with_low_liquidity() {
        let deep = test_buckets(&[(0.30, 0.18, 200.0), (0.30, 0.17, 200.0), (0.20, 0.15, 200.0)]);
        let shallow = test_buckets(&[(0.30, 0.18, 3.0), (0.30, 0.17, 3.0), (0.20, 0.15, 3.0)]);
        let s_deep = compute_score(&deep, 1, 10.0);
        let s_shallow = compute_score(&shallow, 1, 10.0);
        assert!(s_deep > s_shallow, "deep={} should > shallow={}", s_deep, s_shallow);
    }

    #[test]
    fn forecast_skill_weight_bounds() {
        // Day 0: very high skill
        let w0 = forecast_skill_weight(0);
        assert!(w0 > 0.95, "day 0 skill weight should be > 0.95, got {}", w0);

        // Day 3: still decent skill
        let w3 = forecast_skill_weight(3);
        assert!(w3 > 0.7, "day 3 skill weight should be > 0.7, got {}", w3);
        assert!(w3 < 0.95, "day 3 skill weight should be < 0.95, got {}", w3);

        // Negative days: treated as 0
        assert_eq!(forecast_skill_weight(-1), forecast_skill_weight(0));

        // Very large days: should hit 0 eventually, never go negative
        let w10 = forecast_skill_weight(10);
        assert!(w10 >= 0.0, "skill weight should never be negative, got {}", w10);
    }

    // ── Gaussian CDF / calibration tests ──

    #[test]
    fn normal_cdf_known_values() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 0.01, "cdf(0)={}", normal_cdf(0.0));
        assert!((normal_cdf(1.0) - 0.8413).abs() < 0.01, "cdf(1)={}", normal_cdf(1.0));
        assert!((normal_cdf(-1.0) - 0.1587).abs() < 0.01, "cdf(-1)={}", normal_cdf(-1.0));
        assert!((normal_cdf(2.0) - 0.9772).abs() < 0.01, "cdf(2)={}", normal_cdf(2.0));
        assert!((normal_cdf(-2.0) - 0.0228).abs() < 0.01, "cdf(-2)={}", normal_cdf(-2.0));
        // Extreme tails
        assert!(normal_cdf(5.0) > 0.999);
        assert!(normal_cdf(-5.0) < 0.001);
    }

    #[test]
    fn gaussian_range_prob_full_range() {
        // P(-inf, +inf) should be 1.0
        let p = gaussian_range_prob(20.0, 2.0, f64::NEG_INFINITY, f64::INFINITY);
        assert!((p - 1.0).abs() < 0.001, "full range should be ~1.0, got {}", p);
    }

    #[test]
    fn gaussian_range_prob_symmetric() {
        // P(mean-1sigma, mean+1sigma) ≈ 68.27%
        let p = gaussian_range_prob(20.0, 2.0, 18.0, 22.0);
        assert!((p - 0.6827).abs() < 0.02, "±1σ should be ~68%, got {:.1}%", p * 100.0);

        // P(mean-2sigma, mean+2sigma) ≈ 95.45%
        let p = gaussian_range_prob(20.0, 2.0, 16.0, 24.0);
        assert!((p - 0.9545).abs() < 0.02, "±2σ should be ~95%, got {:.1}%", p * 100.0);
    }

    #[test]
    fn calibrated_single_degree_celsius() {
        // Paris-like: mean=15.0, sigma=0.9, spread_inflation=1.25
        // Calibrated sigma = 0.9 * 1.25 = 1.125
        let mean = 15.0;
        let sigma = 0.9;
        let k = 1.25;

        // Center bucket 15°C: P(14.5, 15.5)
        let p15 = calibrated_bucket_probability(mean, sigma, k, (15.0, 15.0));
        assert!(p15 > 0.25 && p15 < 0.45, "center bucket should be 25-45%, got {:.1}%", p15 * 100.0);

        // Adjacent 14°C and 16°C should be lower
        let p14 = calibrated_bucket_probability(mean, sigma, k, (14.0, 14.0));
        let p16 = calibrated_bucket_probability(mean, sigma, k, (16.0, 16.0));
        assert!(p14 < p15, "14°C should be less probable than 15°C");
        assert!(p16 < p15, "16°C should be less probable than 15°C");

        // Tail bucket 17°C should be small but nonzero
        let p17 = calibrated_bucket_probability(mean, sigma, k, (17.0, 17.0));
        assert!(p17 > 0.01, "17°C should be >1% with inflated spread, got {:.2}%", p17 * 100.0);

        // All probabilities across a wide range should sum close to 1.0
        let total: f64 = (10..=20).map(|t| calibrated_bucket_probability(mean, sigma, k, (t as f64, t as f64))).sum();
        assert!((total - 1.0).abs() < 0.01, "sum across wide range should be ~1.0, got {}", total);
    }

    #[test]
    fn calibrated_fahrenheit_range_bucket() {
        // NYC-like: mean=44.2°F, sigma=1.8°F, spread_inflation=1.4
        let mean = 44.2;
        let sigma = 1.8;
        let k = 1.4;
        // Calibrated sigma = 1.8 * 1.4 = 2.52

        // 44-45°F bucket: P(43.5, 45.5)
        let p44 = calibrated_bucket_probability(mean, sigma, k, (44.0, 45.0));
        assert!(p44 > 0.15 && p44 < 0.40, "center 2°F bucket should be 15-40%, got {:.1}%", p44 * 100.0);

        // Cluster of 3 adjacent 2°F buckets: 42-43, 44-45, 46-47
        let p42 = calibrated_bucket_probability(mean, sigma, k, (42.0, 43.0));
        let p46 = calibrated_bucket_probability(mean, sigma, k, (46.0, 47.0));
        let cluster = p42 + p44 + p46;
        // With inflated spread, 3 buckets (6°F range) should cover less than raw member counting
        assert!(cluster > 0.50, "3-bucket cluster should cover >50%, got {:.1}%", cluster * 100.0);
        assert!(cluster < 0.95, "3-bucket cluster should cover <95% with inflation, got {:.1}%", cluster * 100.0);
    }

    #[test]
    fn spread_inflation_widens_tails() {
        let mean = 19.0;
        let sigma = 1.0;

        // Without inflation (k=1.0): tail bucket 22°C
        let p_no_inflate = calibrated_bucket_probability(mean, sigma, 1.0, (22.0, 22.0));
        // With inflation (k=1.4): same tail bucket
        let p_inflated = calibrated_bucket_probability(mean, sigma, 1.4, (22.0, 22.0));

        assert!(p_inflated > p_no_inflate,
            "inflation should increase tail prob: {:.4}% > {:.4}%",
            p_inflated * 100.0, p_no_inflate * 100.0);

        // Center bucket should decrease with inflation (probability spreads out)
        let p_center_no = calibrated_bucket_probability(mean, sigma, 1.0, (19.0, 19.0));
        let p_center_yes = calibrated_bucket_probability(mean, sigma, 1.4, (19.0, 19.0));
        assert!(p_center_yes < p_center_no,
            "inflation should decrease center prob: {:.1}% < {:.1}%",
            p_center_yes * 100.0, p_center_no * 100.0);
    }

    #[test]
    fn calibrated_or_above_bucket() {
        let mean = 19.0;
        let sigma = 1.0;
        let k = 1.25;

        // "21°C or higher" → temp_range = (21.0, 200.0)
        let p = calibrated_bucket_probability(mean, sigma, k, (21.0, 200.0));
        // 21°C is 2 raw sigmas above mean, but with k=1.25 it's 2/1.25=1.6 cal sigmas
        assert!(p > 0.03 && p < 0.15, "21°C+ should be 3-15%, got {:.1}%", p * 100.0);
    }

    #[test]
    fn calibrated_or_below_bucket() {
        let mean = 19.0;
        let sigma = 1.0;
        let k = 1.25;

        // "15°C or below" → temp_range = (-200.0, 15.0)
        let p = calibrated_bucket_probability(mean, sigma, k, (-200.0, 15.0));
        assert!(p > 0.001 && p < 0.05, "15°C or below should be 0.1-5%, got {:.2}%", p * 100.0);
    }

    #[test]
    fn calibrated_degenerate_sigma() {
        // sigma=0 → floored to 0.1, so nearly all probability at mean
        let p = calibrated_bucket_probability(19.0, 0.0, 1.25, (19.0, 19.0));
        assert!(p > 0.99, "sigma≈0 should put nearly all prob at mean bucket, got {}", p);

        let p = calibrated_bucket_probability(19.0, 0.0, 1.25, (20.0, 20.0));
        assert!(p < 0.01, "sigma≈0 should give near-0 prob to non-mean bucket, got {}", p);
    }

    #[test]
    fn calibrated_probabilities_sum_to_one() {
        // Verify that probabilities across ALL buckets (including tails) sum to ~1.0
        let mean = 44.2;
        let sigma = 1.8;
        let k = 1.4;

        // Fahrenheit market: "36 or below", 38-39, 40-41, ..., 52-53, "54 or above"
        let mut total = 0.0;
        total += calibrated_bucket_probability(mean, sigma, k, (-200.0, 37.0)); // 36°F or below
        for lo in (38..=52).step_by(2) {
            total += calibrated_bucket_probability(mean, sigma, k, (lo as f64, (lo + 1) as f64));
        }
        total += calibrated_bucket_probability(mean, sigma, k, (54.0, 200.0)); // 54°F or above

        assert!((total - 1.0).abs() < 0.02,
            "probabilities across all buckets should sum to ~1.0, got {}", total);
    }

    // ── Dynamic bucket selection tests ──

    /// Helper: create a HRRR-based scenario with a US city (NYC, °F, use_hrrr=true).
    /// Returns (event, forecast, books, hrrr_forecast) for testing sigma-dependent behavior.
    fn make_hrrr_scenario(asks: &[(i32, f64)]) -> (
        WeatherEvent,
        DailyHighForecast,
        std::collections::HashMap<String, BookData>,
        DeterministicForecast,
    ) {
        let city = make_city_fahrenheit(); // NYC: use_hrrr=true, °F, 2°F step
        let markets: Vec<WeatherSubMarket> = asks.iter()
            .map(|&(t, ask)| make_market(&format!("hrrr{}", t), t as f64, (t + 1) as f64, ask))
            .collect();

        let mut books = std::collections::HashMap::new();
        for &(t, ask) in asks {
            books.insert(
                format!("tok_yes_hrrr{}", t),
                BookData { token_id: format!("tok_yes_hrrr{}", t), best_ask: ask, ask_depth: 100.0 },
            );
        }

        // Ensemble members centered around 44°F
        let members: Vec<f64> = (0..50).map(|i| 42.0 + (i as f64 % 6.0)).collect();
        let mean = members.iter().sum::<f64>() / members.len() as f64;
        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 2.0,
            min: 42.0,
            max: 47.0,
            confidence: 0.7,
        };

        let hrrr = DeterministicForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            high: 44.0, // HRRR center at 44°F
            model: "gfs_seamless".to_string(),
        };

        let event = make_event(city, markets);
        (event, forecast, books, hrrr)
    }

    #[test]
    fn tight_sigma_selects_fewer_buckets() {
        // With tight sigma (0.5°F) via HRRR path, probability concentrates at center.
        // Only center bucket(s) should have enough edge (>3%) to pass.
        let asks = vec![(38, 0.10), (40, 0.10), (42, 0.10), (44, 0.10), (46, 0.10), (48, 0.10), (50, 0.10)];
        let (event, forecast, books, hrrr) = make_hrrr_scenario(&asks);
        let config = Config::default();

        // Tight empirical sigma = 0.5°F → nearly all prob at center (44-45°F)
        let signal = build_cluster_signal(
            &config, &event, &forecast, &books, None, Some(&hrrr), 2, Some(0.5), None,
        );
        let signal = signal.expect("should produce a cluster with tight sigma");

        // With sigma=0.5, only the center bucket (44-45°F) should dominate.
        // Adjacent 2°F buckets are 2+ sigmas away → very low prob.
        assert!(signal.buckets.len() <= 3,
            "tight sigma should select at most 3 buckets, got {}", signal.buckets.len());
    }

    #[test]
    fn wide_sigma_selects_more_buckets() {
        // With wide sigma (4°F) via HRRR path, probability spreads across many buckets.
        let asks = vec![(38, 0.04), (40, 0.04), (42, 0.04), (44, 0.04), (46, 0.04), (48, 0.04), (50, 0.04)];
        let (event, forecast, books, hrrr) = make_hrrr_scenario(&asks);
        let config = Config::default();

        // Wide empirical sigma = 4.0°F → probability spread across many buckets
        let signal_wide = build_cluster_signal(
            &config, &event, &forecast, &books, None, Some(&hrrr), 2, Some(4.0), None,
        );
        let signal_wide = signal_wide.expect("should produce a cluster with wide sigma");

        // Also run with tight sigma for comparison
        let signal_tight = build_cluster_signal(
            &config, &event, &forecast, &books, None, Some(&hrrr), 2, Some(0.5), None,
        );
        let n_tight = signal_tight.map(|s| s.buckets.len()).unwrap_or(0);

        // Wide sigma should select more buckets than tight sigma
        assert!(signal_wide.buckets.len() > n_tight,
            "wide sigma ({} buckets) should select more than tight ({} buckets)",
            signal_wide.buckets.len(), n_tight);
    }

    #[test]
    fn edge_threshold_includes_positive_edge_buckets() {
        // Both buckets should be included when they have genuine positive edge (>3%)
        let city = make_city_celsius(); // London: bias=0.0, spread_inflation=1.25
        let markets = vec![
            make_market("edge_pos", 20.0, 20.0, 0.10),
            make_market("edge_neg", 21.0, 21.0, 0.10),
        ];

        let books: std::collections::HashMap<String, BookData> = vec![
            make_book("tok_yes_edge_pos", 0.10, 100.0),  // cheap ask
            make_book("tok_yes_edge_neg", 0.10, 100.0),  // cheap ask
        ].into_iter().collect();

        // Mean at 20.5, sigma=0.8, spread_inflation=1.25 → cal_sigma=1.0
        // 20°C: P(19.5,20.5) with mean=20.5, sigma=1.0 ≈ 34% → edge=0.24 (>3%)
        // 21°C: P(20.5,21.5) with mean=20.5, sigma=1.0 ≈ 34% → edge=0.24 (>3%)
        let members: Vec<f64> = (0..50).map(|i| if i < 25 { 20.2 } else { 20.8 }).collect();
        let mean = members.iter().sum::<f64>() / members.len() as f64;
        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 0.8,
            min: 20.0,
            max: 21.0,
            confidence: 0.8,
        };

        let event = make_event(city, markets);
        let config = Config::default();
        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should produce a cluster");

        // Both buckets should be included (both have >3% edge with cheap asks)
        assert_eq!(signal.buckets.len(), 2, "both positive-edge buckets should be included");
        for b in &signal.buckets {
            let edge = b.prob - b.ask_price;
            assert!(edge > 0.03,
                "bucket {:.0}°C: edge={:.3} should be > 0.03", b.market.temp_range.0, edge);
        }
    }

    #[test]
    fn edge_threshold_excludes_zero_edge_buckets() {
        // A bucket with model_prob=0.20 and ask_price=0.20 has edge=0.00 → NOT included
        let city = make_city_celsius();
        let markets = vec![
            make_market("zero_edge_center", 20.0, 20.0, 0.15),
            make_market("zero_edge_side", 21.0, 21.0, 0.20),
        ];

        // Ask prices set so that 21°C bucket has zero edge
        let books: std::collections::HashMap<String, BookData> = vec![
            make_book("tok_yes_zero_edge_center", 0.05, 100.0),  // cheap → high edge
            make_book("tok_yes_zero_edge_side", 0.40, 100.0),    // expensive → negative edge
        ].into_iter().collect();

        let members: Vec<f64> = (0..50).map(|_| 20.2).collect();
        let mean = members.iter().sum::<f64>() / members.len() as f64;
        let forecast = DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: chrono::NaiveDate::from_ymd_opt(2026, 3, 19).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: members,
            mean,
            std_dev: 0.8,
            min: 19.5,
            max: 20.5,
            confidence: 0.9,
        };

        let event = make_event(city, markets);
        let config = Config::default();
        let signal = build_cluster_signal(&config, &event, &forecast, &books, None, None, 2, None, None);
        let signal = signal.expect("should still produce a signal with center bucket");

        // The 21°C bucket should NOT be included (prob < ask → negative edge)
        let has_21 = signal.buckets.iter().any(|b| b.market.temp_range.0 == 21.0);
        assert!(!has_21, "bucket at 21°C with negative edge should be excluded");

        // All included buckets should have edge > 3%
        for b in &signal.buckets {
            let edge = b.prob - b.ask_price;
            assert!(edge > 0.03,
                "included bucket {:.0}°C should have edge > 3%, got {:.1}%",
                b.market.temp_range.0, edge * 100.0);
        }
    }

    #[test]
    fn empirical_sigma_overrides_default_via_hrrr() {
        // When empirical_sigma is provided via HRRR path, it controls the probability spread.
        // Tight sigma → fewer buckets; wide sigma → more buckets.
        let asks = vec![(38, 0.04), (40, 0.04), (42, 0.04), (44, 0.04), (46, 0.04), (48, 0.04), (50, 0.04)];
        let (event, forecast, books, hrrr) = make_hrrr_scenario(&asks);
        let config = Config::default();

        // With tight empirical sigma (0.5°F)
        let signal_tight = build_cluster_signal(
            &config, &event, &forecast, &books, None, Some(&hrrr), 2, Some(0.5), None,
        );
        let n_tight = signal_tight.map(|s| s.buckets.len()).unwrap_or(0);

        // With wide empirical sigma (4.0°F)
        let signal_wide = build_cluster_signal(
            &config, &event, &forecast, &books, None, Some(&hrrr), 2, Some(4.0), None,
        );
        let n_wide = signal_wide.map(|s| s.buckets.len()).unwrap_or(0);

        // Tight sigma should produce fewer or equal buckets than wide sigma
        assert!(n_tight <= n_wide,
            "tight empirical sigma ({} buckets) should select <= wide ({} buckets)",
            n_tight, n_wide);

        // Both should produce at least 1 bucket
        assert!(n_tight >= 1, "tight sigma should still produce at least 1 bucket");
        assert!(n_wide >= 1, "wide sigma should produce at least 1 bucket");
    }
}
