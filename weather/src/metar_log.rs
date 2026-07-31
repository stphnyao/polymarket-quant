//! Daily METAR high temperature logger.
//! Fetches daily max from aviationweather.gov for all cities and appends to CSV.

use anyhow::{Context, Result};
use chrono::{Utc, Datelike};
use std::collections::HashMap;
use std::path::Path;

const METAR_API: &str = "https://aviationweather.gov/api/data/metar";

/// Fetch the daily high temperature from METAR for a station.
/// Returns None if no data available or temp couldn't be determined.
pub async fn fetch_daily_high(
    http: &reqwest::Client,
    station: &str,
) -> Result<Option<f64>> {
    let resp = http
        .get(METAR_API)
        .query(&[
            ("ids", station),
            ("hours", "36"),
            ("format", "json"),
        ])
        .timeout(std::time::Duration::from_secs(15))
        .send()
        .await
        .context("METAR fetch failed")?;

    let data: Vec<serde_json::Value> = resp.json().await.context("METAR parse failed")?;

    if data.is_empty() {
        return Ok(None);
    }

    // Group observations by date (UTC), find daily max temp
    let mut daily_temps: HashMap<String, Vec<f64>> = HashMap::new();

    for obs in &data {
        let time = obs.get("reportTime")
            .or_else(|| obs.get("obsTime"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let temp = obs.get("temp").and_then(|v| v.as_f64());

        if let (Some(date), Some(t)) = (time.get(..10), temp) {
            daily_temps.entry(date.to_string()).or_default().push(t);
        }
    }

    // Return yesterday's high (today might be incomplete)
    let yesterday = (Utc::now() - chrono::Duration::days(1))
        .format("%Y-%m-%d")
        .to_string();

    if let Some(temps) = daily_temps.get(&yesterday) {
        let max = temps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        Ok(Some(max))
    } else {
        // Try today if yesterday not available
        let today = Utc::now().format("%Y-%m-%d").to_string();
        if let Some(temps) = daily_temps.get(&today) {
            let max = temps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            Ok(Some(max))
        } else {
            Ok(None)
        }
    }
}

/// Append a METAR daily high record to the CSV log.
pub fn append_to_log(
    log_path: &str,
    date: &str,
    station: &str,
    city: &str,
    temp_c: f64,
    temp_f: f64,
) -> Result<()> {
    let file_exists = Path::new(log_path).exists();

    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .context("Failed to open METAR log")?;

    use std::io::Write;
    if !file_exists {
        writeln!(file, "date,station,city,temp_c,temp_f,logged_at")?;
    }

    writeln!(
        file,
        "{},{},{},{:.1},{:.1},{}",
        date, station, city, temp_c, temp_f,
        Utc::now().to_rfc3339(),
    )?;

    Ok(())
}

/// Fetch and log METAR daily highs for all cities.
pub async fn log_all_cities(http: &reqwest::Client, log_path: &str) {
    let cities = crate::city::CITIES;
    let yesterday = (Utc::now() - chrono::Duration::days(1))
        .format("%Y-%m-%d")
        .to_string();

    for city in cities {
        match fetch_daily_high(http, city.station).await {
            Ok(Some(temp_c)) => {
                let temp_f = temp_c * 9.0 / 5.0 + 32.0;
                if let Err(e) = append_to_log(
                    log_path, &yesterday, city.station, city.display_name, temp_c, temp_f,
                ) {
                    tracing::warn!("Failed to log METAR for {}: {e}", city.display_name);
                } else {
                    tracing::info!(
                        "METAR: {} ({}) yesterday high: {:.1}°C / {:.1}°F",
                        city.display_name, city.station, temp_c, temp_f,
                    );
                }
            }
            Ok(None) => {
                tracing::debug!("METAR: {} ({}) — no data for yesterday", city.display_name, city.station);
            }
            Err(e) => {
                tracing::debug!("METAR: {} ({}) fetch error: {e}", city.display_name, city.station);
            }
        }
        // Rate limit — don't hammer the API
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}
