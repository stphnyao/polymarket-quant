//! BTC Hourly Up/Down trading bot.
//!
//! Strategy: Buy the winning side at $0.99 when BTC (Chainlink) is $50+
//! from the hourly candle open. Hold to resolution.

use anyhow::Result;
use chrono::Utc;
use std::time::Instant;

use crate::clob::{ClobClient, OrderSide, OrderType};

const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";
const BUY_PRICE: f64 = 0.99;
const MIN_BTC_DIFF: f64 = 50.0;       // only buy when BTC is $50+ from strike
const MAX_POSITION_FRAC: f64 = 1.0 / 3.0;
const CHECK_INTERVAL: u64 = 30;       // check every 30 seconds
const LOG_FILE: &str = "/opt/polymarket-weather/hourly_log.csv";
const CHAINLINK_BTC_USD: &str = "0xc907E116054Ad103354f2D350FD2514433D57F6f";
const POLYGON_RPC: &str = "https://1rpc.io/matic";

#[derive(Debug, Clone)]
pub struct HourlyMarket {
    pub slug: String,
    pub condition_id: String,
    pub token_up: String,
    pub token_down: String,
    pub end_ts: i64,
    pub fee_rate: u32,
    pub title: String,
}

async fn send_discord(msg: &str, slug: &str) {
    let webhook_url = match std::env::var("DISCORD_WEBHOOK_BTC5M") {
        Ok(url) => url,
        Err(_) => return,
    };
    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("Hourly Bot | {}", msg),
            "fields": [{ "name": "Market", "value": slug, "inline": false }],
            "color": if msg.contains("WIN") { 0x2ecc71 } else if msg.contains("LOSS") { 0xe74c3c } else { 0x3498db },
            "footer": { "text": "hourly-bot" },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });
    let http = reqwest::Client::new();
    let _ = http.post(&webhook_url).json(&payload)
        .timeout(std::time::Duration::from_secs(3)).send().await;
}

async fn fetch_btc_chainlink(http: &reqwest::Client) -> f64 {
    let payload = serde_json::json!({
        "jsonrpc": "2.0",
        "method": "eth_call",
        "params": [{"to": CHAINLINK_BTC_USD, "data": "0xfeaf968c"}, "latest"],
        "id": 1
    });
    match http.post(POLYGON_RPC).json(&payload)
        .timeout(std::time::Duration::from_secs(3)).send().await
    {
        Ok(r) => {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if let Some(result) = v.get("result").and_then(|r| r.as_str()) {
                    if result.len() >= 130 {
                        if let Ok(answer) = i128::from_str_radix(&result[66..130], 16) {
                            return answer as f64 / 1e8;
                        }
                    }
                }
            }
            0.0
        }
        Err(_) => 0.0,
    }
}

pub async fn get_hourly_market(http: &reqwest::Client) -> Result<Option<HourlyMarket>> {
    // Hourly markets use the series slug "btc-up-or-down-hourly"
    // Fetch active events from the series
    let url = format!("{}/events?series_slug=btc-up-or-down-hourly&active=true&limit=1", GAMMA_BASE);
    let resp: Vec<serde_json::Value> = match http.get(&url)
        .timeout(std::time::Duration::from_secs(5))
        .send().await
    {
        Ok(r) => r.json().await.unwrap_or_default(),
        Err(e) => {
            tracing::warn!("Hourly market fetch error: {}", e);
            return Ok(None);
        }
    };

    if resp.is_empty() {
        return Ok(None);
    }

    let event = &resp[0];
    let title = event.get("title").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let slug = event.get("slug").and_then(|v| v.as_str()).unwrap_or("").to_string();

    let markets_val = match event.get("markets") {
        Some(v) => v,
        None => return Ok(None),
    };
    let markets: Vec<serde_json::Value> = if markets_val.is_string() {
        serde_json::from_str(markets_val.as_str().unwrap_or("[]")).unwrap_or_default()
    } else {
        serde_json::from_value(markets_val.clone()).unwrap_or_default()
    };

    if markets.is_empty() {
        return Ok(None);
    }

    let m = &markets[0];
    let condition_id = m.get("conditionId").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let tokens_str = m.get("clobTokenIds").and_then(|v| v.as_str()).unwrap_or("[]");
    let tokens: Vec<String> = serde_json::from_str(tokens_str).unwrap_or_default();
    let end_str = m.get("endDate").and_then(|v| v.as_str()).unwrap_or("");
    let end_ts = chrono::DateTime::parse_from_rfc3339(end_str)
        .map(|dt| dt.timestamp()).unwrap_or(0);
    let fee_rate = m.get("takerBaseFee")
        .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
        .unwrap_or(0) as u32;

    if tokens.len() < 2 {
        return Ok(None);
    }

    Ok(Some(HourlyMarket {
        slug, condition_id,
        token_up: tokens[0].clone(), token_down: tokens[1].clone(),
        end_ts, fee_rate, title,
    }))
}

fn log_trade(slug: &str, direction: &str, price: f64, shares: f64, btc_diff: f64, status: &str) {
    let exists = std::path::Path::new(LOG_FILE).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(LOG_FILE)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,direction,price,shares,btc_diff,status");
        }
        let _ = writeln!(file, "{},{},{},{:.3},{:.1},{:.2},{}",
            Utc::now().to_rfc3339(), slug, direction, price, shares, btc_diff, status);
    }
}

pub async fn run_hourly_bot(clob: &ClobClient, dry_run: bool) {
    let http = reqwest::Client::new();

    tracing::info!("=== BTC Hourly Bot ===");
    tracing::info!("  Buy: ${:.2}, MinDiff: ${:.0}, Position: {:.0}% of balance",
        BUY_PRICE, MIN_BTC_DIFF, MAX_POSITION_FRAC * 100.0);
    tracing::info!("  Dry run: {}", dry_run);

    let bal = clob.get_usdc_balance().await.unwrap_or(0.0);
    tracing::info!("  USDC balance: ${:.2}", bal);

    loop {
        // Find current hourly market
        let market = match get_hourly_market(&http).await {
            Ok(Some(m)) => m,
            Ok(None) => {
                tracing::debug!("No hourly market found, retrying in 60s...");
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                continue;
            }
            Err(e) => {
                tracing::warn!("Market fetch error: {e}");
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                continue;
            }
        };

        let now = Utc::now().timestamp();
        let remaining = market.end_ts - now;

        if remaining <= 0 {
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            continue;
        }

        // Fetch Chainlink candle open (at start of hour)
        let candle_open = fetch_btc_chainlink(&http).await;
        if candle_open < 1000.0 {
            tracing::warn!("Failed to fetch Chainlink price");
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            continue;
        }

        tracing::info!("{} | CL open=${:.2} | {}min left",
            market.title, candle_open, remaining / 60);

        // Monitor and trade loop for this hour
        let mut ordered = false;
        let mut order_id: Option<String> = None;
        let mut order_side: Option<String> = None;

        while !ordered {
            let now = Utc::now().timestamp();
            let remaining = market.end_ts - now;

            if remaining <= 5 {
                break; // too late
            }

            // Fetch current Chainlink price
            let btc_now = fetch_btc_chainlink(&http).await;
            if btc_now < 1000.0 {
                tokio::time::sleep(std::time::Duration::from_secs(CHECK_INTERVAL)).await;
                continue;
            }

            let diff = btc_now - candle_open;
            let abs_diff = diff.abs();

            if abs_diff >= MIN_BTC_DIFF {
                let (side, token) = if diff > 0.0 {
                    ("UP", &market.token_up)
                } else {
                    ("DOWN", &market.token_down)
                };

                tracing::info!("  TRIGGER! {} | CL=${:.2} diff={:+.2} | {}min left",
                    side, btc_now, diff, remaining / 60);

                if dry_run {
                    tracing::info!("  DRY RUN — would buy {} at ${:.2}", side, BUY_PRICE);
                    log_trade(&market.slug, side, BUY_PRICE, 0.0, abs_diff, "DRY_RUN");
                    ordered = true;
                    break;
                }

                // Check balance and size
                let balance = clob.get_usdc_balance().await.unwrap_or(0.0);
                let affordable = (balance * MAX_POSITION_FRAC / BUY_PRICE).floor().max(5.0);
                if affordable * BUY_PRICE > balance {
                    tracing::warn!("  Balance too low: ${:.2}", balance);
                    log_trade(&market.slug, side, BUY_PRICE, 0.0, abs_diff, "SKIP_LOW_BALANCE");
                    ordered = true;
                    break;
                }

                tracing::info!("  Placing {} order: {:.0}sh @ ${:.2} (bal=${:.2})",
                    side, affordable, BUY_PRICE, balance);

                let t0 = Instant::now();
                match clob.place_order(
                    token, BUY_PRICE, affordable,
                    OrderSide::Buy, OrderType::Gtc, false, market.fee_rate,
                ).await {
                    Ok(resp) => {
                        let ms = t0.elapsed().as_millis();
                        tracing::info!("  {} order: {} status={} | {}ms",
                            side, resp.order_id, resp.status, ms);
                        order_id = Some(resp.order_id);
                        order_side = Some(side.to_string());
                        log_trade(&market.slug, side, BUY_PRICE, affordable, abs_diff,
                            &format!("ORDER_{}", resp.status));
                        send_discord(
                            &format!("ORDER {} {:.0}sh @ ${:.2} | diff=${:.0}",
                                side, affordable, BUY_PRICE, abs_diff),
                            &market.slug,
                        ).await;
                    }
                    Err(e) => {
                        tracing::warn!("  Order error: {}", e);
                        log_trade(&market.slug, side, BUY_PRICE, affordable, abs_diff, "ERROR");
                    }
                }
                ordered = true;
            } else {
                tracing::debug!("  CL=${:.2} diff={:+.2} (need ${:.0}) | {}min left",
                    btc_now, diff, MIN_BTC_DIFF, remaining / 60);
            }

            tokio::time::sleep(std::time::Duration::from_secs(CHECK_INTERVAL)).await;
        }

        // Wait for resolution
        let remaining = market.end_ts - Utc::now().timestamp();
        if remaining > 0 {
            tracing::info!("  Waiting {}min for resolution...", remaining / 60);
            tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 5)).await;
        }

        // Check fills and redeem
        if let Some(oid) = &order_id {
            let side = order_side.as_deref().unwrap_or("?");
            let filled_token = if side == "UP" { &market.token_up } else { &market.token_down };

            match clob.get_order(oid).await {
                Ok(order) => {
                    let matched: f64 = order.get("size_matched")
                        .and_then(|v| v.as_str())
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0.0);
                    let status = order.get("status")
                        .and_then(|v| v.as_str())
                        .unwrap_or("?");
                    tracing::info!("  Order status={} matched={:.1}", status, matched);

                    if matched > 0.1 {
                        // Redeem
                        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                        let bal_before = clob.get_usdc_balance().await.unwrap_or(0.0);

                        if let Ok(rlr_key) = std::env::var("RELAYER_API_KEY") {
                            for attempt in 1..=5 {
                                if let Ok(rlr) = crate::simple_relayer::SimpleRelayer::new(
                                    clob.signer().clone(), &rlr_key,
                                ) {
                                    let _ = rlr.redeem_positions(&market.condition_id).await;
                                    tracing::info!("  Redeem attempt {}/5", attempt);
                                }

                                tokio::time::sleep(std::time::Duration::from_secs(60)).await;

                                let (tb, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
                                if tb < 0.1 {
                                    let bal_after = clob.get_usdc_balance().await.unwrap_or(0.0);
                                    let redeemed = bal_after - bal_before;
                                    if redeemed > 0.5 {
                                        tracing::info!("  WIN! ${:.2} → ${:.2} (+${:.2})",
                                            bal_before, bal_after, redeemed);
                                        log_trade(&market.slug, side, BUY_PRICE, matched, 0.0,
                                            &format!("WIN_+${:.2}", redeemed));
                                        send_discord(
                                            &format!("WIN +${:.2}", redeemed),
                                            &market.slug,
                                        ).await;
                                    } else {
                                        tracing::info!("  LOSS — redeemed ${:.2}", redeemed);
                                        log_trade(&market.slug, side, BUY_PRICE, matched, 0.0, "LOSS");
                                        send_discord("LOSS", &market.slug).await;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                Err(e) => tracing::warn!("  Order check error: {}", e),
            }
        }

        // Wait before next hour
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
    }
}
