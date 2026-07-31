use chrono::{DateTime, Utc};

use crate::config::Config;
use crate::discovery::{WeatherEvent, WeatherSubMarket};
use crate::weather_client::DailyHighForecast;

/// A 3-bucket cluster trade opportunity.
#[derive(Debug, Clone)]
pub struct ClusterSignal {
    pub city_display: String,
    pub event_slug: String,
    /// The 3 buckets to buy (center ± 1 degree)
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
            && self.buckets.len() == 3
            && self.buckets.iter().all(|b| b.ask_depth >= 5.0) // need liquidity
    }

    /// Total cost to buy `shares_each` of each bucket at ASK prices
    pub fn total_cost(&self, shares_each: f64) -> f64 {
        self.buckets.iter().map(|b| b.ask_price * shares_each).sum()
    }
}

/// CLOB order book data for a token
#[derive(Debug, Clone)]
pub struct BookData {
    pub token_id: String,
    pub best_ask: f64,
    pub ask_depth: f64, // shares available within 5c of best ask
}

/// Find the best cluster signal across all events.
///
/// For each city/event:
/// 1. Find the 3 buckets nearest the forecast mean
/// 2. Look up actual CLOB ask prices from `books`
/// 3. Calculate cluster_prob and edge using real ask prices
///
/// Returns all valid cluster signals sorted by edge (best first).
pub fn find_cluster_signals(
    _config: &Config,
    events: &[WeatherEvent],
    forecasts: &[(String, DailyHighForecast)],
    books: &std::collections::HashMap<String, BookData>,
    nbm_forecasts: &[(String, crate::weather_client::DeterministicForecast)], // NBM for US cities
) -> Vec<ClusterSignal> {
    let mut signals = Vec::new();

    for event in events {
        // Find forecast for this event's city and date
        let forecast = match forecasts.iter().find(|(slug, f)| {
            slug == event.city.slug_name && f.target_date == event.target_date
        }) {
            Some((_, f)) => f,
            None => continue,
        };

        if forecast.member_daily_highs.is_empty() {
            continue;
        }

        // Skip events with too few open markets
        if event.markets.len() < 3 {
            continue;
        }

        // Look up NBM forecast for this event (US cities only)
        let nbm = nbm_forecasts.iter().find(|(slug, f)| {
            slug == event.city.slug_name && f.target_date == event.target_date
        });

        let signal = build_cluster_signal(_config, event, forecast, books, nbm.map(|(_, f)| f));
        if let Some(s) = signal {
            signals.push(s);
        }
    }

    signals.sort_by(|a, b| b.edge.partial_cmp(&a.edge).unwrap_or(std::cmp::Ordering::Equal));
    signals
}

fn build_cluster_signal(
    _config: &Config,
    event: &WeatherEvent,
    forecast: &DailyHighForecast,
    books: &std::collections::HashMap<String, BookData>,
    nbm: Option<&crate::weather_client::DeterministicForecast>,
) -> Option<ClusterSignal> {
    // For US cities with NBM: use NBM as cluster center (already bias-corrected by 31-model blend)
    // For international cities: use ensemble mean + static bias
    let (mean, model_name) = if let Some(nbm_forecast) = nbm {
        (nbm_forecast.high, "NBM")
    } else {
        (forecast.mean + event.city.bias, match event.city.model {
            crate::city::ForecastModel::Gfs => "GFS+bias",
            crate::city::ForecastModel::Ecmwf => "ECMWF+bias",
        })
    };

    // Shift ensemble members to align with the chosen center.
    // If NBM: shift = NBM_high - ensemble_mean (align ensemble to NBM center)
    // If no NBM: shift = static bias
    let shift = mean - forecast.mean;
    let corrected_members: Vec<f64> = forecast.member_daily_highs.iter()
        .map(|&t| t + shift)
        .collect();

    // Round the corrected mean to find the center bucket
    // For °F markets with 2°F-wide buckets, step by 2 to avoid hitting the same bucket twice
    let is_fahrenheit = event.city.temp_unit == crate::city::TempUnit::Fahrenheit;
    let center = mean.round() as i32;
    let step = if is_fahrenheit { 2 } else { 1 };
    let target_values: Vec<i32> = vec![center - step, center, center + step];

    // Find the 3 markets matching these buckets (no duplicates)
    let mut buckets = Vec::new();
    let mut used_market_ids: Vec<String> = Vec::new();

    for target in &target_values {
        let target_f = *target as f64;

        // Find a market whose range contains this target value (skip already-used markets)
        let market = event.markets.iter().find(|m| {
            if used_market_ids.contains(&m.market_id) {
                return false;
            }
            let (lo, hi) = m.temp_range;
            if lo == hi {
                // Single degree bucket — match with METAR rounding
                (lo - 0.5..lo + 0.5).contains(&target_f)
            } else if lo < -100.0 {
                // "X or below" bucket
                target_f <= hi
            } else if hi > 100.0 {
                // "X or above" bucket
                target_f >= lo
            } else {
                // Range bucket (e.g., 80-81)
                target_f >= lo && target_f <= hi
            }
        });

        if let Some(m) = market {
            // Skip if price is basically 0 or 1 (no edge possible)
            if m.yes_price < 0.005 || m.yes_price > 0.995 {
                continue;
            }

            // Calculate probability using bias-corrected members
            let prob = if m.temp_range.0 == m.temp_range.1 {
                // Single degree °C bucket: METAR rounds to nearest whole degree
                metar_probability_from_members(&corrected_members, m.temp_range.0)
            } else {
                // Range bucket (e.g., 38-39°F): count members whose rounded value falls in range
                let lo = m.temp_range.0;
                let hi = m.temp_range.1;
                let in_range = corrected_members.iter()
                    .filter(|&&t| {
                        let rounded = t.round();
                        rounded >= lo && rounded <= hi
                    })
                    .count();
                in_range as f64 / corrected_members.len().max(1) as f64
            };

            // Look up actual ask price from CLOB book
            let (ask_price, ask_depth) = match books.get(&m.token_id_yes) {
                Some(bd) if bd.best_ask > 0.0 && bd.best_ask < 0.99 => {
                    (bd.best_ask, bd.ask_depth)
                }
                _ => {
                    // No book data or ask is at $0.99+ (no real sellers)
                    continue;
                }
            };

            used_market_ids.push(m.market_id.clone());
            buckets.push(BucketBuy {
                market: m.clone(),
                yes_price: m.yes_price,
                ask_price,
                ask_depth,
                prob,
            });
        }
    }

    // Need exactly 3 buckets, each with some probability
    if buckets.len() != 3 {
        return None;
    }
    // Every bucket must have at least 1% probability (otherwise we're throwing money away)
    if buckets.iter().any(|b| b.prob < 0.01) {
        return None;
    }

    // Use ACTUAL ask prices for edge calculation (what we'd really pay)
    let combined_cost: f64 = buckets.iter().map(|b| b.ask_price).sum();
    let cluster_prob: f64 = buckets.iter().map(|b| b.prob).sum();
    let cluster_prob = cluster_prob.min(1.0);
    let edge = cluster_prob - combined_cost;

    Some(ClusterSignal {
        city_display: event.city.display_name.to_string(),
        event_slug: event.slug.clone(),
        buckets,
        combined_cost,
        cluster_prob,
        edge,
        forecast_mean: mean,
        model: model_name.to_string(),
        timestamp: Utc::now(),
    })
}

/// Calculate probability from bias-corrected members that METAR rounds to `target`.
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

        // 11.3 rounds to 11, 11.6 rounds to 12, 12.0 → 12, 12.4 → 12, 12.5 → 13 (note: Rust rounds 0.5 to even, but we want standard rounding)
        // Actually rust f64.round() rounds half away from zero: 12.5 → 13
        assert!((metar_probability_from_members(&f.member_daily_highs, 11.0) - 1.0 / 6.0).abs() < 0.01); // 11.3
        assert!((metar_probability_from_members(&f.member_daily_highs, 12.0) - 3.0 / 6.0).abs() < 0.01); // 11.6, 12.0, 12.4
        assert!((metar_probability_from_members(&f.member_daily_highs, 13.0) - 2.0 / 6.0).abs() < 0.01); // 12.5, 13.1
    }
}
