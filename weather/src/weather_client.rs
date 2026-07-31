use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDate, Timelike, Utc};
use serde::Deserialize;
use std::collections::HashMap;
use std::time::Instant;

use crate::city::{CityConfig, ForecastModel, TempUnit};

const ENSEMBLE_URL: &str = "https://ensemble-api.open-meteo.com/v1/ensemble";
const FORECAST_URL: &str = "https://api.open-meteo.com/v1/forecast";

/// Deterministic forecast from NBM (US) or other single-model source.
#[derive(Debug, Clone)]
pub struct DeterministicForecast {
    pub city: String,
    pub target_date: NaiveDate,
    pub high: f64,
    pub model: String,
}

/// Ensemble forecast for a city's daily high temperature.
#[derive(Debug, Clone)]
pub struct DailyHighForecast {
    pub city: String,
    pub target_date: NaiveDate,
    pub fetch_time: DateTime<Utc>,
    /// Each member's daily max temperature on the target date.
    pub member_daily_highs: Vec<f64>,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub confidence: f64,
}

impl DailyHighForecast {
    /// Fraction of ensemble members whose daily high falls in [temp_min, temp_max].
    pub fn probability_in_range(&self, temp_min: f64, temp_max: f64) -> f64 {
        if self.member_daily_highs.is_empty() {
            return 0.0;
        }
        let count = self
            .member_daily_highs
            .iter()
            .filter(|&&t| t >= temp_min && t <= temp_max)
            .count();
        count as f64 / self.member_daily_highs.len() as f64
    }
}

/// Client for fetching weather forecasts from Open-Meteo ensemble API.
pub struct WeatherClient {
    http: reqwest::Client,
    cache: HashMap<String, (Instant, Vec<DailyHighForecast>)>,
    /// Minimum seconds between API calls for the same city.
    cache_duration_secs: u64,
    /// Hash of raw response data per city — detects actual forecast changes.
    data_hashes: HashMap<String, String>,
    /// Whether the last fetch detected a model update.
    pub last_fetch_was_new: bool,
    /// NBM deterministic forecast cache (10-minute TTL, catches hourly updates)
    nbm_cache: HashMap<String, (Instant, Vec<DeterministicForecast>)>,
    /// HRRR deterministic forecast cache (10-minute TTL, HRRR updates hourly)
    hrrr_cache: HashMap<String, (Instant, Vec<DeterministicForecast>)>,
    /// Tracks which release window we last captured data for.
    /// Once all cities have fresh data for a window, stop polling until next window.
    captured_window: Option<u32>,
    captured_cities: std::collections::HashSet<String>,
}

impl WeatherClient {
    pub fn new(_cache_duration_secs: u64) -> Self {
        Self {
            http: reqwest::Client::new(),
            cache: HashMap::new(),
            cache_duration_secs: 60,
            data_hashes: HashMap::new(),
            last_fetch_was_new: false,
            nbm_cache: HashMap::new(),
            hrrr_cache: HashMap::new(),
            captured_window: None,
            captured_cities: std::collections::HashSet::new(),
        }
    }

    // GFS release windows (start_min, end_min)
    const WINDOWS: [(u32, u32); 4] = [(180, 270), (540, 630), (900, 990), (1260, 1350)];

    /// Which release window are we currently in? Returns start_min or None.
    fn current_window() -> Option<u32> {
        let time_mins = chrono::Utc::now().hour() * 60 + chrono::Utc::now().minute();
        for (start, end) in Self::WINDOWS {
            if time_mins >= start && time_mins <= end {
                return Some(start);
            }
        }
        None
    }

    /// Dynamic cache duration based on GFS model release windows.
    fn current_cache_secs(&self) -> u64 {
        match Self::current_window() {
            Some(window) => {
                // In a release window — check if we already captured this one
                if self.captured_window == Some(window)
                    && self.captured_cities.len() >= crate::city::CITIES.len()
                {
                    // Already got all cities for this window, wait for next
                    1800
                } else {
                    60 // 1 minute — still waiting for new data
                }
            }
            None => {
                // Outside any window
                1800 // 30 minutes
            }
        }
    }

    /// Check if the most recent fetch for a city returned new data.
    pub fn forecast_changed(&self) -> bool {
        self.last_fetch_was_new
    }

    /// Fetch ensemble daily-high forecasts for a city using its preferred model.
    ///
    /// GFS: 31 members (30 perturbed + 1 control)
    /// ECMWF: 51 members (50 perturbed + 1 control)
    /// Sets `last_fetch_was_new` if the data changed since last fetch.
    pub async fn get_daily_high_forecasts(
        &mut self,
        city: &CityConfig,
        forecast_days: u32,
    ) -> Result<Vec<DailyHighForecast>> {
        self.last_fetch_was_new = false;
        let model_name = match city.model {
            ForecastModel::Gfs => "gfs_seamless",
            ForecastModel::Ecmwf => "ecmwf_ifs025",
        };
        let cache_key = format!("{},{},{}", city.latitude, city.longitude, model_name);

        // Reset captured state when entering a new window
        if let Some(window) = Self::current_window() {
            if self.captured_window != Some(window) {
                self.captured_window = Some(window);
                self.captured_cities.clear();
            }
        }

        let cache_secs = self.current_cache_secs();
        if let Some((fetched_at, cached)) = self.cache.get(&cache_key) {
            if fetched_at.elapsed().as_secs() < cache_secs {
                return Ok(cached.clone());
            }
        }

        let temp_unit = match city.temp_unit {
            TempUnit::Fahrenheit => "fahrenheit",
            TempUnit::Celsius => "celsius",
        };

        let resp = self
            .http
            .get(ENSEMBLE_URL)
            .query(&[
                ("latitude", city.latitude.to_string()),
                ("longitude", city.longitude.to_string()),
                ("hourly", "temperature_2m".to_string()),
                ("models", model_name.to_string()),
                ("forecast_days", forecast_days.to_string()),
                ("temperature_unit", temp_unit.to_string()),
                ("timezone", "UTC".to_string()),
            ])
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .await
            .context("Open-Meteo request failed")?;

        // Read raw text to hash, then parse
        let raw_text = resp.text().await.context("Failed to read Open-Meteo response")?;

        // Content hash to detect actual model updates
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        raw_text.hash(&mut hasher);
        let new_hash = format!("{:016x}", hasher.finish());

        if let Some(old_hash) = self.data_hashes.get(&cache_key) {
            if *old_hash != new_hash {
                self.last_fetch_was_new = true;
                tracing::info!(
                    "FORECAST UPDATE: {} data changed (new model run)",
                    city.display_name,
                );
                // Mark this city as captured for the current window
                self.captured_cities.insert(cache_key.clone());
                if self.captured_cities.len() >= crate::city::CITIES.len() {
                    tracing::info!(
                        "FORECAST UPDATE: All {} cities captured for this window — pausing until next",
                        self.captured_cities.len(),
                    );
                }
            }
        } else {
            self.last_fetch_was_new = true;
            self.captured_cities.insert(cache_key.clone());
        }
        self.data_hashes.insert(cache_key.clone(), new_hash);

        let data: EnsembleResponse = serde_json::from_str(&raw_text)
            .context("Failed to parse Open-Meteo response")?;

        let forecasts = parse_daily_highs(&data, city)?;

        self.cache
            .insert(cache_key, (Instant::now(), forecasts.clone()));
        Ok(forecasts)
    }

    /// Fetch NBM deterministic daily max forecast for US cities.
    /// NBM blends 31 models with local bias correction — better than raw GFS + static bias.
    /// Updates hourly (vs GFS every 6 hours).
    /// CONUS only — returns None for non-US cities.
    pub async fn get_nbm_forecast(
        &mut self,
        city: &CityConfig,
        forecast_days: u32,
    ) -> Result<Vec<DeterministicForecast>> {
        if city.model != ForecastModel::Gfs {
            return Ok(vec![]);
        }

        // Cache NBM for 10 minutes (catches hourly updates without spamming)
        let cache_key = format!("nbm_{},{}", city.latitude, city.longitude);
        if let Some((fetched_at, cached)) = self.nbm_cache.get(&cache_key) {
            if fetched_at.elapsed().as_secs() < 600 {
                return Ok(cached.clone());
            }
        }

        let temp_unit = match city.temp_unit {
            TempUnit::Fahrenheit => "fahrenheit",
            TempUnit::Celsius => "celsius",
        };

        let resp = self
            .http
            .get(FORECAST_URL)
            .query(&[
                ("latitude", city.latitude.to_string()),
                ("longitude", city.longitude.to_string()),
                ("daily", "temperature_2m_max".to_string()),
                ("models", "ncep_nbm_conus".to_string()),
                ("forecast_days", forecast_days.to_string()),
                ("temperature_unit", temp_unit.to_string()),
                ("timezone", "UTC".to_string()),
            ])
            .timeout(std::time::Duration::from_secs(15))
            .send()
            .await
            .context("Open-Meteo NBM request failed")?;

        let data: serde_json::Value = resp
            .json()
            .await
            .context("Failed to parse NBM response")?;

        let dates = data
            .get("daily")
            .and_then(|d| d.get("time"))
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();

        let maxes = data
            .get("daily")
            .and_then(|d| d.get("temperature_2m_max"))
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();

        let mut forecasts = Vec::new();
        for (date_val, max_val) in dates.iter().zip(maxes.iter()) {
            let date_str = date_val.as_str().unwrap_or("");
            let high = max_val.as_f64().unwrap_or(0.0);

            if let Ok(date) = chrono::NaiveDate::parse_from_str(date_str, "%Y-%m-%d") {
                forecasts.push(DeterministicForecast {
                    city: city.slug_name.to_string(),
                    target_date: date,
                    high,
                    model: "NBM".to_string(),
                });
            }
        }

        self.nbm_cache.insert(cache_key, (Instant::now(), forecasts.clone()));
        Ok(forecasts)
    }

    /// Fetch HRRR deterministic forecast (via Open-Meteo gfs_seamless which blends HRRR for US).
    /// Used for cities with use_hrrr=true for higher-accuracy probability estimation.
    pub async fn get_hrrr_forecast(
        &mut self,
        city: &CityConfig,
        forecast_days: u32,
    ) -> Result<Vec<DeterministicForecast>> {
        if !city.use_hrrr {
            return Ok(vec![]);
        }

        // Cache HRRR for 10 minutes (HRRR updates hourly)
        let cache_key = format!("hrrr_{},{}", city.latitude, city.longitude);
        if let Some((fetched_at, cached)) = self.hrrr_cache.get(&cache_key) {
            if fetched_at.elapsed().as_secs() < 600 {
                return Ok(cached.clone());
            }
        }

        let temp_unit = match city.temp_unit {
            TempUnit::Fahrenheit => "fahrenheit",
            TempUnit::Celsius => "celsius",
        };

        let resp = self
            .http
            .get(FORECAST_URL)
            .query(&[
                ("latitude", city.latitude.to_string()),
                ("longitude", city.longitude.to_string()),
                ("daily", "temperature_2m_max".to_string()),
                ("models", "gfs_seamless".to_string()),
                ("forecast_days", forecast_days.to_string()),
                ("temperature_unit", temp_unit.to_string()),
                ("timezone", "UTC".to_string()),
            ])
            .timeout(std::time::Duration::from_secs(15))
            .send()
            .await
            .context("Open-Meteo HRRR request failed")?;

        let data: serde_json::Value = resp
            .json()
            .await
            .context("Failed to parse HRRR response")?;

        let dates = data
            .get("daily")
            .and_then(|d| d.get("time"))
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();

        let maxes = data
            .get("daily")
            .and_then(|d| d.get("temperature_2m_max"))
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();

        let mut forecasts = Vec::new();
        for (date_val, max_val) in dates.iter().zip(maxes.iter()) {
            let date_str = date_val.as_str().unwrap_or("");
            let high = match max_val.as_f64() {
                Some(h) if h > -200.0 => h,
                _ => continue,
            };

            if let Ok(date) = chrono::NaiveDate::parse_from_str(date_str, "%Y-%m-%d") {
                forecasts.push(DeterministicForecast {
                    city: city.slug_name.to_string(),
                    target_date: date,
                    high,
                    model: "HRRR".to_string(),
                });
            }
        }

        self.hrrr_cache.insert(cache_key, (Instant::now(), forecasts.clone()));
        Ok(forecasts)
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }
}

// ── Open-Meteo response types ──

#[derive(Debug, Deserialize)]
struct EnsembleResponse {
    hourly: Option<EnsembleHourly>,
}

#[derive(Debug, Deserialize)]
struct EnsembleHourly {
    time: Vec<String>,
    #[serde(flatten)]
    members: HashMap<String, Vec<Option<f64>>>,
}

/// Parse ensemble response into per-day daily high forecasts.
fn parse_daily_highs(
    data: &EnsembleResponse,
    city: &CityConfig,
) -> Result<Vec<DailyHighForecast>> {
    let hourly = data
        .hourly
        .as_ref()
        .context("No hourly data in response")?;

    // Identify member keys (30 perturbed + 1 control = 31 total)
    let mut member_keys: Vec<&String> = hourly
        .members
        .keys()
        .filter(|k| k.starts_with("temperature_2m_member"))
        .collect();

    // Include control run (temperature_2m) as the 31st member
    let control_key = "temperature_2m".to_string();
    if hourly.members.contains_key(&control_key) {
        member_keys.push(&control_key);
    }

    if member_keys.is_empty() {
        anyhow::bail!("No ensemble member data found");
    }

    // Group hours by date
    let mut date_hours: HashMap<NaiveDate, Vec<usize>> = HashMap::new();
    for (i, time_str) in hourly.time.iter().enumerate() {
        if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(time_str, "%Y-%m-%dT%H:%M") {
            date_hours.entry(dt.date()).or_default().push(i);
        }
    }

    let fetch_time = Utc::now();
    let mut forecasts = Vec::new();

    let mut dates: Vec<NaiveDate> = date_hours.keys().copied().collect();
    dates.sort();

    for date in dates {
        let hour_indices = &date_hours[&date];

        // For each member, find the max temperature across all hours of this date
        let mut member_highs = Vec::with_capacity(member_keys.len());

        for key in &member_keys {
            let values = &hourly.members[*key];
            let daily_max = hour_indices
                .iter()
                .filter_map(|&i| values.get(i).and_then(|v| *v))
                .fold(f64::NEG_INFINITY, f64::max);

            if daily_max.is_finite() {
                member_highs.push(daily_max);
            }
        }

        if member_highs.is_empty() {
            continue;
        }

        let n = member_highs.len() as f64;
        let mean = member_highs.iter().sum::<f64>() / n;
        let variance = member_highs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let std_dev = variance.sqrt();
        let min = member_highs.iter().copied().fold(f64::INFINITY, f64::min);
        let max = member_highs
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let confidence = if std_dev < 2.0 {
            0.9
        } else if std_dev < 4.0 {
            0.7
        } else if std_dev < 6.0 {
            0.5
        } else {
            0.3
        };

        forecasts.push(DailyHighForecast {
            city: city.slug_name.to_string(),
            target_date: date,
            fetch_time,
            member_daily_highs: member_highs,
            mean,
            std_dev,
            min,
            max,
            confidence,
        });
    }

    Ok(forecasts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_in_range_all() {
        let f = DailyHighForecast {
            city: "test".into(),
            target_date: NaiveDate::from_ymd_opt(2026, 3, 16).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: vec![50.0, 52.0, 54.0, 56.0, 58.0],
            mean: 54.0,
            std_dev: 3.0,
            min: 50.0,
            max: 58.0,
            confidence: 0.7,
        };
        assert!((f.probability_in_range(49.0, 59.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn probability_in_range_partial() {
        let f = DailyHighForecast {
            city: "test".into(),
            target_date: NaiveDate::from_ymd_opt(2026, 3, 16).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: vec![50.0, 52.0, 54.0, 56.0, 58.0],
            mean: 54.0,
            std_dev: 3.0,
            min: 50.0,
            max: 58.0,
            confidence: 0.7,
        };
        // 54, 56 are in [53, 57]
        assert!((f.probability_in_range(53.0, 57.0) - 0.4).abs() < 1e-10);
    }

    #[test]
    fn probability_in_range_none() {
        let f = DailyHighForecast {
            city: "test".into(),
            target_date: NaiveDate::from_ymd_opt(2026, 3, 16).unwrap(),
            fetch_time: Utc::now(),
            member_daily_highs: vec![50.0, 52.0],
            mean: 51.0,
            std_dev: 1.0,
            min: 50.0,
            max: 52.0,
            confidence: 0.9,
        };
        assert!((f.probability_in_range(60.0, 70.0)).abs() < 1e-10);
    }
}
