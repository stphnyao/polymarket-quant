//! BTC 5-minute Post-Resolution bot with Coinbase lead-price bands.
//!
//! Strategy: Use Coinbase L2 mid-price to determine direction and conviction.
//! At T-2s and T-1s before candle close, fire FAK buy on the leader side.
//! Buy price is determined by lead_pct bands (higher conviction = lower buy price).
//!
//! Lead_pct = |coinbase_mid - candle_open| / candle_open × 100

use anyhow::Result;
use chrono::Utc;
use std::time::Instant;

use crate::clob::{ClobClient, OrderSide, OrderType};
use crate::coinbase_feed::{FeedState, SharedCoinbaseState};

const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";
const MIN_BALANCE: f64 = 2.0;
const CONNECT_AT: i64 = 30;
const LOG_FILE: &str = "/opt/polymarket-weather/postres5m_trades.csv";

// Lead-price bands: (lead_min_pct, lead_max_pct, buy_price)
// Higher lead = more conviction, can buy cheaper (more profit per share)
const BANDS: [(f64, f64, f64); 5] = [
    (0.0, 0.1, 0.99),   // Dead even: only buy at $0.99
    (0.1, 0.5, 0.98),   // Slight edge
    (0.5, 1.0, 0.97),   // Moderate
    (1.0, 1.5, 0.95),   // Strong
    (1.5, 2.0, 0.93),   // Very strong
];
const MAX_LEAD_PCT: f64 = 2.0;  // Skip if > 2% (book already swept)
const NEAR_BASE_SKIP_BPS: f64 = 1.0; // Skip if within 1 bps of $0.50

#[derive(Debug, Clone)]
struct Btc5mMarket {
    slug: String,
    condition_id: String,
    token_up: String,
    token_down: String,
    end_ts: i64,
    fee_rate: u32,
    title: String,
}

fn current_5m_slug() -> String {
    let ts = Utc::now().timestamp();
    let current_5m = (ts / 300) * 300;
    format!("btc-updown-5m-{}", current_5m)
}

async fn get_current_market(http: &reqwest::Client) -> Result<Option<Btc5mMarket>> {
    let slug = current_5m_slug();
    let url = format!("{}/events?slug={}", GAMMA_BASE, slug);

    let resp: Vec<serde_json::Value> = http
        .get(&url)
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await?
        .json()
        .await?;

    if resp.is_empty() { return Ok(None); }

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
    if markets.is_empty() { return Ok(None); }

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
    if tokens.len() < 2 { return Ok(None); }

    Ok(Some(Btc5mMarket {
        slug, condition_id,
        token_up: tokens[0].clone(), token_down: tokens[1].clone(),
        end_ts, fee_rate, title,
    }))
}

fn band_for_lead(lead_pct: f64) -> Option<f64> {
    for (min, max, price) in &BANDS {
        if lead_pct >= *min && lead_pct < *max {
            return Some(*price);
        }
    }
    None
}

async fn send_discord(direction: &str, price: f64, shares: f64, status: &str, slug: &str, lead_pct: f64) {
    let webhook_url = match std::env::var("DISCORD_WEBHOOK_BTC5M")
        .or_else(|_| std::env::var("DISCORD_WEBHOOK_PENNY"))
    {
        Ok(url) => url,
        Err(_) => return,
    };

    let color = if status.contains("WIN") { 0x2ecc71 }
        else if status.contains("ERROR") || status.contains("LOSS") { 0xe74c3c }
        else { 0x3498db };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("5m PostRes {} | {}", direction, status),
            "fields": [
                { "name": "Market", "value": slug, "inline": false },
                { "name": "Price", "value": format!("${:.2}", price), "inline": true },
                { "name": "Shares", "value": format!("{:.0}", shares), "inline": true },
                { "name": "Lead%", "value": format!("{:.3}%", lead_pct), "inline": true },
            ],
            "color": color,
            "footer": { "text": "postres-5m-v2" },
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
             lead_pct: f64, cb_mid: f64, cb_open: f64, latency_ms: u128, status: &str) {
    let exists = std::path::Path::new(LOG_FILE).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(LOG_FILE)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,direction,price,shares,lead_pct,cb_mid,cb_open,latency_ms,status");
        }
        let _ = writeln!(file, "{},{},{},{:.3},{:.1},{:.4},{:.2},{:.2},{},{}",
            Utc::now().to_rfc3339(), slug, direction, price, shares,
            lead_pct, cb_mid, cb_open, latency_ms, status);
    }
}

pub async fn run_postres5m_bot(clob: &ClobClient, coinbase: SharedCoinbaseState, dry_run: bool) {
    let http = reqwest::Client::new();

    let trade_size: f64 = std::env::var("POSTRES5M_TRADE_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0); // 0 = full balance

    tracing::info!("=== BTC 5-Min Post-Resolution Bot v2 (Coinbase bands) ===");
    tracing::info!("  Bands: {:?}", BANDS);
    tracing::info!("  MaxLead={:.1}%, NearBaseSkip={:.1}bps, dry_run={}", MAX_LEAD_PCT, NEAR_BASE_SKIP_BPS, dry_run);

    let bal = clob.get_usdc_balance().await.unwrap_or(0.0);
    tracing::info!("  USDC balance: ${:.2}", bal);

    loop {
        let market = match get_current_market(&http).await {
            Ok(Some(m)) => m,
            Ok(None) => {
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                continue;
            }
            Err(e) => {
                tracing::warn!("Market fetch error: {e}");
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                continue;
            }
        };

        let now = Utc::now().timestamp();
        let remaining = market.end_ts - now;

        if remaining <= 0 {
            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            continue;
        }

        // Wait until close approaches
        if remaining > CONNECT_AT {
            let wait = (remaining - CONNECT_AT) as u64;
            tracing::info!("{} — waiting {}s...", market.title, wait);
            tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
            continue;
        }

        // Get the candle open from Coinbase period anchors
        let candle_start_ts = {
            let ts = Utc::now().timestamp();
            (ts / 300) * 300
        };

        let cb_open = {
            let guard = coinbase.read().await;
            guard.period_anchors_5m.iter()
                .rev()
                .find(|a| a.period_open_ts == candle_start_ts)
                .map(|a| a.anchor_price)
        };

        let cb_open = match cb_open {
            Some(p) if p > 1000.0 => p,
            _ => {
                // Fallback: use current mid as approximate open (first candle after startup)
                let guard = coinbase.read().await;
                match guard.mid_price {
                    Some(p) if p > 1000.0 => {
                        tracing::debug!("  No 5m anchor, using current mid ${:.2} as fallback", p);
                        p
                    }
                    _ => {
                        tracing::warn!("  No Coinbase price available, waiting...");
                        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                        continue;
                    }
                }
            }
        };

        tracing::info!("{} — CB open=${:.2}, monitoring...", market.title, cb_open);

        match execute_at_close(&market, clob, &coinbase, dry_run, cb_open, trade_size).await {
            Ok(_) => {}
            Err(e) => tracing::warn!("Execution error: {e}"),
        }

        // Wait for candle to finish
        let remaining = market.end_ts - Utc::now().timestamp();
        if remaining > 0 {
            tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 5)).await;
        } else {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        }
    }
}

async fn execute_at_close(
    market: &Btc5mMarket,
    clob: &ClobClient,
    coinbase: &SharedCoinbaseState,
    dry_run: bool,
    cb_open: f64,
    trade_size: f64,
) -> Result<()> {
    let mut ordered = false;
    let mut order_direction: Option<String> = None;
    let mut order_price: f64 = 0.0;
    let mut order_shares: f64 = 0.0;
    let mut last_lead_pct: f64 = 0.0;
    let mut last_cb_mid: f64 = 0.0;

    // Two checkpoints: T-2s (30% size) and T-1s (70% size)
    let checkpoints: [(i64, f64); 2] = [
        (2, 0.30),  // tau=2s, 30% of size
        (1, 0.70),  // tau=1s, 70% of size
    ];

    for (tau_sec, size_frac) in &checkpoints {
        // Wait until checkpoint
        loop {
            let remaining = market.end_ts - Utc::now().timestamp();
            if remaining <= *tau_sec { break; }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }

        // Both ticks fire independently — don't break after T-2s fills

        // Read Coinbase state
        let (feed_state, cb_mid) = {
            let guard = coinbase.read().await;
            (guard.feed_state, guard.mid_price.unwrap_or(0.0))
        };

        if feed_state != FeedState::Healthy {
            tracing::warn!("  T-{}s | Coinbase feed not healthy ({:?}), skipping", tau_sec, feed_state);
            continue;
        }

        if cb_mid < 1000.0 {
            tracing::warn!("  T-{}s | Coinbase mid invalid: ${:.2}", tau_sec, cb_mid);
            continue;
        }

        last_cb_mid = cb_mid;

        // Calculate lead percentage
        let lead_pct = ((cb_mid - cb_open).abs() / cb_open) * 100.0;
        last_lead_pct = lead_pct;
        let direction = if cb_mid >= cb_open { "UP" } else { "DOWN" };

        // Near-base skip
        let distance_bps = ((cb_mid - cb_open).abs() / cb_open) * 10_000.0;
        if distance_bps < NEAR_BASE_SKIP_BPS {
            tracing::info!("  T-{}s | lead={:.4}% ({:.1}bps) — too close to base, skip",
                tau_sec, lead_pct, distance_bps);
            log_trade(&market.slug, direction, 0.0, 0.0, lead_pct, cb_mid, cb_open, 0, "SKIP_NEAR_BASE");
            continue;
        }

        // Max lead skip
        if lead_pct >= MAX_LEAD_PCT {
            tracing::info!("  T-{}s | lead={:.3}% > {:.1}% — too late, book swept", tau_sec, lead_pct, MAX_LEAD_PCT);
            log_trade(&market.slug, direction, 0.0, 0.0, lead_pct, cb_mid, cb_open, 0, "SKIP_LATE");
            continue;
        }

        // Get band price
        let buy_price = match band_for_lead(lead_pct) {
            Some(p) => p,
            None => {
                tracing::info!("  T-{}s | lead={:.3}% — no matching band", tau_sec, lead_pct);
                continue;
            }
        };

        let winner_token = if direction == "UP" { &market.token_up } else { &market.token_down };

        tracing::info!("  T-{}s | {} | CB mid=${:.2} open=${:.2} lead={:.3}% → buy@${:.2}",
            tau_sec, direction, cb_mid, cb_open, lead_pct, buy_price);

        // Balance check
        let balance = clob.get_usdc_balance().await.unwrap_or(0.0);
        if balance < MIN_BALANCE {
            tracing::warn!("  Balance too low: ${:.2}", balance);
            log_trade(&market.slug, direction, buy_price, 0.0, lead_pct, cb_mid, cb_open, 0, "LOW_BALANCE");
            break;
        }

        let notional = if trade_size > 0.0 {
            (trade_size * size_frac).min(balance - 0.10)
        } else {
            (balance - 0.10) * size_frac
        };
        let shares = (notional / buy_price).floor().max(2.0);

        if dry_run {
            tracing::info!("  DRY RUN — FAK {} {:.0}@${:.2} (tau={}s, {:.0}%)",
                direction, shares, buy_price, tau_sec, size_frac * 100.0);
            log_trade(&market.slug, direction, buy_price, shares, lead_pct, cb_mid, cb_open, 0,
                &format!("DRY_T{}s", tau_sec));
            send_discord(direction, buy_price, shares,
                &format!("DRY T-{}s", tau_sec), &market.slug, lead_pct).await;
            order_direction = Some(direction.to_string());
            order_price = buy_price;
            order_shares = shares;
            // Don't break — try both checkpoints in dry run
            continue;
        }

        // FAK buy at band price
        let t0 = Instant::now();
        match clob.place_order(
            winner_token, buy_price, shares,
            OrderSide::Buy, OrderType::Fak, false, market.fee_rate,
        ).await {
            Ok(resp) => {
                let ms = t0.elapsed().as_millis();
                tracing::info!("  FAK {} {:.0}@${:.2}: {} status={} filled={:.1} | {}ms",
                    direction, shares, buy_price, resp.order_id, resp.status, resp.shares_filled, ms);
                log_trade(&market.slug, direction, buy_price, shares, lead_pct, cb_mid, cb_open, ms,
                    &format!("ORDER_T{}s_{}", tau_sec, resp.status));
                send_discord(direction, buy_price, shares,
                    &format!("T-{}s {}", tau_sec, resp.status), &market.slug, lead_pct).await;

                if resp.shares_filled > 0.0 || resp.status == "matched" {
                    ordered = true;
                    order_direction = Some(direction.to_string());
                    order_price = buy_price;
                    order_shares += resp.shares_filled.max(shares);
                }
            }
            Err(e) => {
                let ms = t0.elapsed().as_millis();
                let err_str = e.to_string();
                if err_str.contains("no orders found") {
                    tracing::info!("  T-{}s | No asks to match, will retry at T-1s", tau_sec);
                } else {
                    tracing::warn!("  FAK error: {} | {}ms", e, ms);
                }
                log_trade(&market.slug, direction, buy_price, shares, lead_pct, cb_mid, cb_open, ms,
                    &format!("ERROR_T{}s: {}", tau_sec, e));
            }
        }
    }

    // Redemption
    if !ordered && !dry_run {
        tracing::info!("  No fill this candle (lead={:.3}%)", last_lead_pct);
        return Ok(());
    }

    if dry_run {
        // Log dry run result
        let remaining = market.end_ts - Utc::now().timestamp();
        if remaining > 0 {
            tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 2)).await;
        }
        let direction = order_direction.as_deref().unwrap_or("?");
        // Check Coinbase close
        let cb_close = {
            let guard = coinbase.read().await;
            guard.mid_price.unwrap_or(0.0)
        };
        let actual_winner = if cb_close >= cb_open { "UP" } else { "DOWN" };
        let won = direction == actual_winner;
        if won {
            tracing::info!("  DRY WIN! {} (CB close=${:.2}, lead={:.3}%)", direction, cb_close, last_lead_pct);
        } else {
            tracing::info!("  DRY LOSS. {} won, we had {} (CB close=${:.2})", actual_winner, direction, cb_close);
        }
        return Ok(());
    }

    // Wait for resolution
    let remaining = market.end_ts - Utc::now().timestamp();
    if remaining > 0 {
        tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 5)).await;
    }

    let direction = order_direction.as_deref().unwrap_or("?");
    let filled_token = if direction == "UP" { &market.token_up } else { &market.token_down };

    tokio::time::sleep(std::time::Duration::from_secs(15)).await;

    let (token_bal, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
    if token_bal < 0.1 {
        tracing::info!("  No tokens held — FAK didn't fill");
        return Ok(());
    }

    tracing::info!("  Holding {:.1} {} tokens, redeeming...", token_bal, direction);
    let bal_before = clob.get_usdc_balance().await.unwrap_or(0.0);

    let rlr_key = match std::env::var("RELAYER_API_KEY") {
        Ok(k) => k,
        Err(_) => {
            tracing::info!("  No RELAYER_API_KEY");
            return Ok(());
        }
    };

    for attempt in 1..=5 {
        match crate::simple_relayer::SimpleRelayer::new(clob.signer().clone(), &rlr_key) {
            Ok(rlr) => {
                match rlr.redeem_positions(&market.condition_id).await {
                    Ok(()) => tracing::info!("  Redeem attempt {}/5 submitted", attempt),
                    Err(e) => tracing::warn!("  Redeem attempt {}/5 error: {}", attempt, e),
                }
            }
            Err(e) => { tracing::warn!("  Relayer error: {}", e); break; }
        }

        tokio::time::sleep(std::time::Duration::from_secs(60)).await;

        let (tb, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
        if tb < 0.1 {
            let bal_after = clob.get_usdc_balance().await.unwrap_or(0.0);
            let redeemed = bal_after - bal_before;
            let status = format!("WIN +${:.2}", redeemed);
            tracing::info!("  {} — ${:.2} → ${:.2}", status, bal_before, bal_after);
            log_trade(&market.slug, direction, order_price, token_bal, last_lead_pct, last_cb_mid, cb_open, 0, &status);
            send_discord(direction, order_price, token_bal, &status, &market.slug, last_lead_pct).await;
            break;
        }
        tracing::warn!("  Still {:.1} tokens after attempt {}/5", tb, attempt);
    }

    Ok(())
}
