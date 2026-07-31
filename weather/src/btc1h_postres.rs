//! BTC 1-Hour Post-Resolution bot.
//!
//! Strategy: After each hourly candle closes, check the Binance 1H kline
//! to determine the winner (close >= open → UP, else DOWN). The CLOB
//! stays open for minutes after resolution. Buy the winner at $0.99,
//! hold for redemption. 100% win rate.
//!
//! Resolution source: Binance BTC/USDT 1H candle (per market rules).

use anyhow::Result;
use chrono::Utc;
use std::time::Instant;

use crate::clob::{ClobClient, OrderSide, OrderType};

const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";
const BINANCE_KLINE_1H: &str = "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1h&limit=2";

const BUY_PRICE: f64 = 0.99;
const MIN_BALANCE: f64 = 2.0;
const LOG_FILE: &str = "/opt/polymarket-weather/postres_trades.csv";

// Month names for slug construction
const MONTHS: [&str; 12] = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
];

#[derive(Debug, Clone)]
struct HourlyMarket {
    slug: String,
    condition_id: String,
    token_up: String,
    token_down: String,
    end_ts: i64,
    fee_rate: u32,
    title: String,
    accepting_orders: bool,
}

/// Build the slug for an hourly market.
/// Format: bitcoin-up-or-down-{month}-{day}-{year}-{hour}{am/pm}-et
fn hourly_slug(hour_ts: i64) -> String {
    let dt = chrono::DateTime::from_timestamp(hour_ts, 0).unwrap();
    // Convert UTC to ET (UTC-4 for EDT, UTC-5 for EST)
    // Polymarket uses ET. During EDT (Mar-Nov), ET = UTC-4.
    let et = dt - chrono::Duration::hours(4);

    let month = MONTHS[et.format("%m").to_string().parse::<usize>().unwrap() - 1];
    let day = et.format("%-d").to_string();
    let year = et.format("%Y").to_string();

    let hour_24 = et.format("%H").to_string().parse::<u32>().unwrap();
    let (hour_12, ampm) = if hour_24 == 0 {
        (12, "am")
    } else if hour_24 < 12 {
        (hour_24, "am")
    } else if hour_24 == 12 {
        (12, "pm")
    } else {
        (hour_24 - 12, "pm")
    };

    format!(
        "bitcoin-up-or-down-{}-{}-{}-{}{}-et",
        month, day, year, hour_12, ampm
    )
}

/// Fetch the hourly market from Gamma API.
async fn get_hourly_market(http: &reqwest::Client, slug: &str) -> Result<Option<HourlyMarket>> {
    let url = format!("{}/events?slug={}", GAMMA_BASE, slug);

    let resp: Vec<serde_json::Value> = http
        .get(&url)
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await?
        .json()
        .await?;

    if resp.is_empty() {
        return Ok(None);
    }

    let event = &resp[0];
    let title = event.get("title").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let markets_val = match event.get("markets") {
        Some(v) => v,
        None => return Ok(None),
    };
    let markets: Vec<serde_json::Value> = if markets_val.is_string() {
        serde_json::from_str(markets_val.as_str().unwrap())?
    } else {
        serde_json::from_value(markets_val.clone())?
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
        .map(|dt| dt.timestamp())
        .unwrap_or(0);
    let fee_rate = m.get("takerBaseFee")
        .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
        .unwrap_or(0) as u32;
    let accepting = m.get("acceptingOrders")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if tokens.len() < 2 {
        return Ok(None);
    }

    Ok(Some(HourlyMarket {
        slug: slug.to_string(),
        condition_id,
        token_up: tokens[0].clone(),
        token_down: tokens[1].clone(),
        end_ts,
        fee_rate,
        title,
        accepting_orders: accepting,
    }))
}

/// Fetch the Binance 1H kline and determine the winner.
/// Returns ("UP", open, close) or ("DOWN", open, close).
async fn get_binance_1h_result(http: &reqwest::Client, candle_open_ts: i64) -> Result<(String, f64, f64)> {
    // Fetch the last 2 klines — the completed one is the one we want
    let resp = http
        .get(BINANCE_KLINE_1H)
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await?;

    let klines: Vec<Vec<serde_json::Value>> = resp.json().await?;

    // Find the kline whose open_time matches our candle
    for kline in &klines {
        let kline_open_ts = kline[0].as_i64().unwrap_or(0) / 1000; // ms → s
        if kline_open_ts == candle_open_ts {
            let open: f64 = kline[1].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let close: f64 = kline[4].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0);

            // Per market rules: "close >= open → UP, otherwise → DOWN"
            let winner = if close >= open { "UP" } else { "DOWN" };
            return Ok((winner.to_string(), open, close));
        }
    }

    // Fallback: use the first (most recent completed) kline
    if let Some(kline) = klines.first() {
        let open: f64 = kline[1].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let close: f64 = kline[4].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let winner = if close >= open { "UP" } else { "DOWN" };
        return Ok((winner.to_string(), open, close));
    }

    anyhow::bail!("No kline data from Binance")
}

async fn send_discord(direction: &str, price: f64, shares: f64, status: &str, slug: &str, open: f64, close: f64) {
    let webhook_url = match std::env::var("DISCORD_WEBHOOK_POSTRES")
        .or_else(|_| std::env::var("DISCORD_WEBHOOK_PENNY"))
    {
        Ok(url) => url,
        Err(_) => return,
    };

    let color = if status.contains("WIN") { 0x2ecc71 }
        else if status.contains("LOSS") || status.contains("ERROR") { 0xe74c3c }
        else { 0x3498db };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("1H PostRes {} | {}", direction, status),
            "fields": [
                { "name": "Market", "value": slug, "inline": false },
                { "name": "Price", "value": format!("${:.2}", price), "inline": true },
                { "name": "Shares", "value": format!("{:.0}", shares), "inline": true },
                { "name": "BIN", "value": format!("O={:.0} C={:.0}", open, close), "inline": true },
            ],
            "color": color,
            "footer": { "text": "postres-1h-bot" },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    let http = reqwest::Client::new();
    let _ = http.post(&webhook_url)
        .json(&payload)
        .timeout(std::time::Duration::from_secs(3))
        .send()
        .await;
}

fn log_trade(slug: &str, direction: &str, price: f64, shares: f64,
             open: f64, close: f64, latency_ms: u128, status: &str) {
    let exists = std::path::Path::new(LOG_FILE).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(LOG_FILE)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,direction,price,shares,bin_open,bin_close,latency_ms,status");
        }
        let _ = writeln!(file, "{},{},{},{:.3},{:.1},{:.2},{:.2},{},{}",
            Utc::now().to_rfc3339(), slug, direction, price, shares,
            open, close, latency_ms, status);
    }
}

pub async fn run_postres_bot(clob: &ClobClient, dry_run: bool) {
    let http = reqwest::Client::new();

    let trade_size: f64 = std::env::var("POSTRES_TRADE_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5.0);

    tracing::info!("=== BTC 1H Post-Resolution Bot ===");
    tracing::info!("  BuyPrice=${:.2}, TradeSize=${:.0}, dry_run={}", BUY_PRICE, trade_size, dry_run);

    let bal = clob.get_usdc_balance().await.unwrap_or(0.0);
    tracing::info!("  USDC balance: ${:.2}", bal);

    loop {
        let now = Utc::now().timestamp();
        let current_hour = (now / 3600) * 3600;
        let next_hour = current_hour + 3600;
        let secs_to_next = next_hour - now;

        // Wait until just after the hour boundary
        if secs_to_next > 10 {
            let wait = secs_to_next - 5; // wake up 5s before the hour
            tracing::info!("Waiting {}s until next hourly candle close...", wait);
            tokio::time::sleep(std::time::Duration::from_secs(wait as u64)).await;
            continue;
        }

        // Wait for the candle to actually close
        if secs_to_next > 0 {
            tokio::time::sleep(std::time::Duration::from_secs(secs_to_next as u64 + 2)).await;
        }

        // The candle that just closed started at current_hour
        let candle_start = current_hour;
        let slug = hourly_slug(candle_start); // slug uses the START hour in ET

        tracing::info!("Candle closed! Checking {}...", slug);

        match trade_postres(&http, clob, dry_run, &slug, candle_start, trade_size).await {
            Ok(_) => {}
            Err(e) => tracing::warn!("Trade error: {}", e),
        }

        // Sleep past this hour boundary to avoid re-triggering
        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
    }
}

async fn trade_postres(
    http: &reqwest::Client,
    clob: &ClobClient,
    dry_run: bool,
    slug: &str,
    candle_start: i64,
    trade_size: f64,
) -> Result<()> {
    // Step 1: Get the Binance result
    let (winner, bin_open, bin_close) = get_binance_1h_result(http, candle_start).await?;
    let diff = bin_close - bin_open;
    tracing::info!("  Binance 1H: open=${:.2} close=${:.2} diff=${:+.2} → {} wins",
        bin_open, bin_close, diff, winner);

    // Step 2: Get the market
    let market = match get_hourly_market(http, slug).await? {
        Some(m) => m,
        None => {
            tracing::warn!("  Market not found: {}", slug);
            log_trade(slug, &winner, BUY_PRICE, 0.0, bin_open, bin_close, 0, "MARKET_NOT_FOUND");
            return Ok(());
        }
    };

    if !market.accepting_orders {
        tracing::warn!("  Market not accepting orders: {}", slug);
        log_trade(slug, &winner, BUY_PRICE, 0.0, bin_open, bin_close, 0, "NOT_ACCEPTING");
        return Ok(());
    }

    tracing::info!("  Market: {} | accepting={}", market.title, market.accepting_orders);

    // Step 3: Check book for the winner token
    let winner_token = if winner == "UP" { &market.token_up } else { &market.token_down };
    let ask_info = clob.get_ask_book(winner_token).await.unwrap_or(None);

    let (exec_price, depth) = match ask_info {
        Some((best_ask, d)) => {
            tracing::info!("  {} ask=${:.2} depth={:.0}", winner, best_ask, d);
            (best_ask, d)
        }
        None => {
            tracing::warn!("  No asks for {} token", winner);
            log_trade(slug, &winner, BUY_PRICE, 0.0, bin_open, bin_close, 0, "NO_ASKS");
            return Ok(());
        }
    };

    if exec_price > BUY_PRICE {
        tracing::info!("  Ask ${:.2} > ${:.2} max, skipping", exec_price, BUY_PRICE);
        log_trade(slug, &winner, exec_price, 0.0, bin_open, bin_close, 0, "ASK_TOO_HIGH");
        return Ok(());
    }

    // Step 4: Calculate size
    let balance = clob.get_usdc_balance().await.unwrap_or(0.0);
    if balance < MIN_BALANCE {
        tracing::warn!("  Balance too low: ${:.2}", balance);
        log_trade(slug, &winner, exec_price, 0.0, bin_open, bin_close, 0, "LOW_BALANCE");
        return Ok(());
    }

    let notional = trade_size.min(balance - 0.50);
    let shares = (notional / exec_price).floor().max(2.0); // min 2 shares for $1 marketable minimum

    tracing::info!("  BUY {} {:.0} shares @ ${:.2} = ${:.2}",
        winner, shares, exec_price, shares * exec_price);

    if dry_run {
        tracing::info!("  DRY RUN — would buy {} {:.0}@${:.2}", winner, shares, exec_price);
        log_trade(slug, &winner, exec_price, shares, bin_open, bin_close, 0, "DRY_RUN");
        send_discord(&winner, exec_price, shares, "DRY_RUN", slug, bin_open, bin_close).await;
        return Ok(());
    }

    // Step 5: Place FOK order (fill-or-kill — take the ask immediately)
    let t0 = Instant::now();
    match clob.place_order(
        winner_token, exec_price, shares,
        OrderSide::Buy, OrderType::Fok, false, market.fee_rate,
    ).await {
        Ok(resp) => {
            let ms = t0.elapsed().as_millis();
            tracing::info!("  ORDER: {} status={} filled={:.1} | {}ms",
                resp.order_id, resp.status, resp.shares_filled, ms);
            log_trade(slug, &winner, exec_price, shares, bin_open, bin_close, ms,
                &format!("ORDER_{}", resp.status));
            send_discord(&winner, exec_price, shares,
                &format!("ORDER {}", resp.status), slug, bin_open, bin_close).await;
        }
        Err(e) => {
            let ms = t0.elapsed().as_millis();
            tracing::warn!("  Order error: {} | {}ms", e, ms);
            log_trade(slug, &winner, exec_price, shares, bin_open, bin_close, ms,
                &format!("ERROR: {}", e));
            send_discord(&winner, exec_price, shares,
                &format!("ERROR: {}", e), slug, bin_open, bin_close).await;
            return Ok(());
        }
    }

    // Step 6: Wait for resolution and redeem
    tracing::info!("  Waiting for resolution...");
    tokio::time::sleep(std::time::Duration::from_secs(120)).await;

    let filled_token = winner_token;
    let (token_bal, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));

    if token_bal < 0.1 {
        tracing::info!("  No tokens held, order may not have filled");
        return Ok(());
    }

    tracing::info!("  Holding {:.1} {} tokens, attempting redemption...", token_bal, winner);
    let bal_before = clob.get_usdc_balance().await.unwrap_or(0.0);

    let rlr_key = match std::env::var("RELAYER_API_KEY") {
        Ok(k) => k,
        Err(_) => {
            tracing::info!("  No RELAYER_API_KEY, skipping redemption");
            return Ok(());
        }
    };

    for attempt in 1..=10 {
        match crate::simple_relayer::SimpleRelayer::new(clob.signer().clone(), &rlr_key) {
            Ok(rlr) => {
                match rlr.redeem_positions(&market.condition_id).await {
                    Ok(()) => tracing::info!("  Redeem attempt {}/10 submitted", attempt),
                    Err(e) => tracing::warn!("  Redeem attempt {}/10 error: {}", attempt, e),
                }
            }
            Err(e) => {
                tracing::warn!("  Relayer error: {}", e);
                break;
            }
        }

        tokio::time::sleep(std::time::Duration::from_secs(60)).await;

        let (tb, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
        if tb < 0.1 {
            let bal_after = clob.get_usdc_balance().await.unwrap_or(0.0);
            let redeemed = bal_after - bal_before;
            let status = format!("WIN +${:.2}", redeemed);
            tracing::info!("  {} — ${:.2} → ${:.2}", status, bal_before, bal_after);
            log_trade(slug, &winner, exec_price, token_bal, bin_open, bin_close, 0, &status);
            send_discord(&winner, exec_price, token_bal, &status, slug, bin_open, bin_close).await;
            return Ok(());
        }
        tracing::warn!("  Still {:.1} tokens after attempt {}/10", tb, attempt);
    }

    Ok(())
}
