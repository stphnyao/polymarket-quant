use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate};
use regex::Regex;
use std::sync::LazyLock;

use crate::city::{self, CityConfig};

const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";

/// A discovered weather temperature event with its sub-markets.
#[derive(Debug, Clone)]
pub struct WeatherEvent {
    pub slug: String,
    pub title: String,
    pub city: &'static CityConfig,
    pub target_date: NaiveDate,
    pub markets: Vec<WeatherSubMarket>,
    pub total_liquidity: f64,
    pub total_volume: f64,
}

/// A single temperature bucket market within an event.
#[derive(Debug, Clone)]
pub struct WeatherSubMarket {
    pub market_id: String,
    pub condition_id: String,
    pub question: String,
    pub bucket_label: String,
    pub temp_range: (f64, f64),
    pub yes_price: f64,
    pub no_price: f64,
    pub liquidity: f64,
    pub volume_24h: f64,
    pub neg_risk: bool,
    pub fee_rate_bps: u32,
    pub token_id_yes: String,
    pub token_id_no: String,
    pub end_date: Option<String>,
}

/// Discover active weather events across all cities for a date range.
pub async fn discover_events(
    http: &reqwest::Client,
    lookahead_days: u32,
) -> Vec<WeatherEvent> {
    let today = chrono::Local::now().date_naive();
    let mut events = Vec::new();

    for day_offset in 0..=lookahead_days {
        let date = today + chrono::Duration::days(day_offset as i64);
        let month = date.format("%B").to_string().to_lowercase();
        let day = date.day();
        let year = date.year();

        for city in city::CITIES {
            let slug = format!(
                "highest-temperature-in-{}-on-{}-{}-{}",
                city.slug_name, month, day, year
            );

            match fetch_event(http, &slug, city, date).await {
                Ok(Some(event)) => {
                    tracing::info!(
                        "Discovered: {} ({} markets, ${:.0} liq)",
                        event.title,
                        event.markets.len(),
                        event.total_liquidity,
                    );
                    events.push(event);
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::debug!("Discovery error for {slug}: {e}");
                }
            }

            // Rate limit: 200ms between requests
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
    }

    tracing::info!(
        "Discovery complete: {} events, {} total markets",
        events.len(),
        events.iter().map(|e| e.markets.len()).sum::<usize>(),
    );
    events
}

async fn fetch_event(
    http: &reqwest::Client,
    slug: &str,
    city: &'static CityConfig,
    target_date: NaiveDate,
) -> Result<Option<WeatherEvent>> {
    let resp = http
        .get(format!("{}/events", GAMMA_BASE))
        .query(&[("slug", slug)])
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .context("Gamma API request failed")?;

    if !resp.status().is_success() {
        return Ok(None);
    }

    let data: Vec<serde_json::Value> = resp.json().await.context("Parse events failed")?;

    let event_data = match data.first() {
        Some(e) if e.get("title").is_some() => e,
        _ => return Ok(None),
    };

    let title = event_data
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let total_liquidity = event_data
        .get("liquidity")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let total_volume = event_data
        .get("volume")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let raw_markets = event_data
        .get("markets")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut markets = Vec::new();
    for m in &raw_markets {
        if m.get("closed").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        if let Some(sub) = parse_sub_market(m) {
            markets.push(sub);
        }
    }

    if markets.is_empty() {
        return Ok(None);
    }

    Ok(Some(WeatherEvent {
        slug: slug.to_string(),
        title,
        city,
        target_date,
        markets,
        total_liquidity,
        total_volume,
    }))
}

fn parse_sub_market(data: &serde_json::Value) -> Option<WeatherSubMarket> {
    let market_id = data.get("id")?.as_str()?.to_string();
    let condition_id = data
        .get("conditionId")
        .or_else(|| data.get("condition_id"))
        .and_then(|v| v.as_str())?
        .to_string();
    let question = data.get("question").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let bucket_label = data
        .get("groupItemTitle")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let temp_range = parse_temp_range(&bucket_label)?;

    // Parse outcome prices (JSON string)
    let prices_str = data
        .get("outcomePrices")
        .and_then(|v| v.as_str())
        .unwrap_or("[]");
    let prices: Vec<String> = serde_json::from_str(prices_str).unwrap_or_default();
    let yes_price: f64 = prices.first().and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let no_price: f64 = prices.get(1).and_then(|s| s.parse().ok()).unwrap_or(1.0 - yes_price);

    let liquidity = data
        .get("liquidityNum")
        .or_else(|| data.get("liquidity"))
        .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
        .unwrap_or(0.0);

    let volume_24h = data
        .get("volume24hr")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let neg_risk = data
        .get("negRisk")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let end_date = data
        .get("endDateIso")
        .or_else(|| data.get("endDate"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    // Parse clobTokenIds (JSON string)
    let clob_str = data
        .get("clobTokenIds")
        .and_then(|v| v.as_str())
        .unwrap_or("[]");
    let clob_ids: Vec<String> = serde_json::from_str(clob_str).unwrap_or_default();
    let token_id_yes = clob_ids.first().cloned().unwrap_or_default();
    let token_id_no = clob_ids.get(1).cloned().unwrap_or_default();

    Some(WeatherSubMarket {
        market_id,
        condition_id,
        question,
        bucket_label,
        temp_range,
        yes_price,
        no_price,
        liquidity,
        volume_24h,
        neg_risk,
        fee_rate_bps: data.get("takerBaseFee")
            .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
            .unwrap_or(0) as u32,
        token_id_yes,
        token_id_no,
        end_date,
    })
}

static RE_BELOW: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(\d+)\s*°?\s*[FC]?\s+or\s+(?:below|lower|less)").unwrap());
static RE_ABOVE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(\d+)\s*°?\s*[FC]?\s*(?:\+|or\s+(?:above|higher|more))").unwrap());
static RE_RANGE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(\d+)\s*-\s*(\d+)\s*°?\s*[FC]?").unwrap());
static RE_SINGLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(\d+)\s*°\s*[FC]?$").unwrap());

/// Parse a temperature range from a bucket label.
pub fn parse_temp_range(label: &str) -> Option<(f64, f64)> {
    let label = label.trim();

    if let Some(caps) = RE_BELOW.captures(label) {
        let val: f64 = caps[1].parse().ok()?;
        return Some((-200.0, val));
    }
    if let Some(caps) = RE_ABOVE.captures(label) {
        let val: f64 = caps[1].parse().ok()?;
        return Some((val, 200.0));
    }
    if let Some(caps) = RE_RANGE.captures(label) {
        let lo: f64 = caps[1].parse().ok()?;
        let hi: f64 = caps[2].parse().ok()?;
        return Some((lo, hi));
    }
    if let Some(caps) = RE_SINGLE.captures(label) {
        let val: f64 = caps[1].parse().ok()?;
        return Some((val, val));
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_range_fahrenheit() {
        assert_eq!(parse_temp_range("58-59°F"), Some((58.0, 59.0)));
    }

    #[test]
    fn parse_range_celsius() {
        assert_eq!(parse_temp_range("12-13°C"), Some((12.0, 13.0)));
    }

    #[test]
    fn parse_below() {
        assert_eq!(parse_temp_range("37°F or below"), Some((-200.0, 37.0)));
    }

    #[test]
    fn parse_above() {
        assert_eq!(parse_temp_range("64°F+"), Some((64.0, 200.0)));
        assert_eq!(parse_temp_range("30°C or above"), Some((30.0, 200.0)));
        assert_eq!(parse_temp_range("21°C or higher"), Some((21.0, 200.0)));
        assert_eq!(parse_temp_range("90°F or more"), Some((90.0, 200.0)));
    }

    #[test]
    fn parse_single() {
        assert_eq!(parse_temp_range("12°C"), Some((12.0, 12.0)));
    }

    #[test]
    fn parse_invalid() {
        assert_eq!(parse_temp_range("sunny skies"), None);
    }
}
