//! BTC 5-minute Coinbase Lead Signal trading bot.
//!
//! Strategy: When Coinbase BTC mid-price is $60+ from its 5-min candle open,
//! post a resting BID for the correct side at our target price.
//! Uses Coinbase L2 WebSocket for real-time mid-price (same source as
//! Chainlink oracle aggregation).

use anyhow::Result;
use chrono::Utc;
use std::time::Instant;

use crate::clob::{ClobClient, OrderSide, OrderType};
use crate::coinbase_feed::{FeedState, SharedCoinbaseState};

const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";

// Strategy parameters
const MIN_DIFF: f64 = 60.0;        // Coinbase mid must be $60+ from candle open
const BID_PRICE: f64 = 0.50;       // Our resting bid price
const MAX_BID: f64 = 0.55;         // Never bid higher than this
const ENTRY_START: i64 = 240;      // Start scanning at 4min before end
const ENTRY_END: i64 = 30;         // Stop placing new bids at 30s (need time to fill)
const CANCEL_AT: i64 = 5;          // Cancel unfilled bids at 5s before end
const POLL_INTERVAL: u64 = 2;      // Check Coinbase state every 2s
const MIN_BALANCE: f64 = 2.0;      // Don't trade if balance below this
const LOG_FILE: &str = "/opt/polymarket-weather/lag_trades.csv";
const PRICE_LOG: &str = "/opt/polymarket-weather/lag_prices.csv";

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

    if tokens.len() < 2 {
        return Ok(None);
    }

    Ok(Some(Btc5mMarket {
        slug, condition_id,
        token_up: tokens[0].clone(), token_down: tokens[1].clone(),
        end_ts, fee_rate, title,
    }))
}

/// Read current Coinbase mid-price from shared state.
async fn get_coinbase_mid(coinbase: &SharedCoinbaseState) -> (f64, bool) {
    let guard = coinbase.read().await;
    let healthy = guard.feed_state == FeedState::Healthy;
    let mid = guard.mid_price.unwrap_or(0.0);
    (mid, healthy)
}

/// Get candle open price from Coinbase period anchors.
async fn get_coinbase_candle_open(coinbase: &SharedCoinbaseState, candle_start_ts: i64) -> f64 {
    let guard = coinbase.read().await;
    guard.period_anchors_5m.iter()
        .rev()
        .find(|a| a.period_open_ts == candle_start_ts)
        .map(|a| a.anchor_price)
        .unwrap_or(0.0)
}

/// Fetch market outcome prices from Gamma API.
async fn fetch_market_prices(http: &reqwest::Client, slug: &str) -> (f64, f64) {
    let url = format!("{}/events?slug={}", GAMMA_BASE, slug);
    let resp = http.get(&url).timeout(std::time::Duration::from_secs(3)).send().await;
    match resp {
        Ok(r) => {
            if let Ok(data) = r.json::<Vec<serde_json::Value>>().await {
                if let Some(event) = data.first() {
                    let markets_val = event.get("markets");
                    if let Some(mv) = markets_val {
                        let markets: Vec<serde_json::Value> = if mv.is_string() {
                            serde_json::from_str(mv.as_str().unwrap_or("[]")).unwrap_or_default()
                        } else {
                            serde_json::from_value(mv.clone()).unwrap_or_default()
                        };
                        if let Some(m) = markets.first() {
                            let prices_str = m.get("outcomePrices")
                                .and_then(|v| v.as_str())
                                .unwrap_or("[]");
                            if let Ok(prices) = serde_json::from_str::<Vec<String>>(prices_str) {
                                if prices.len() >= 2 {
                                    let up_p: f64 = prices[0].parse().unwrap_or(0.0);
                                    let down_p: f64 = prices[1].parse().unwrap_or(0.0);
                                    return (up_p, down_p);
                                }
                            }
                        }
                    }
                }
            }
            (0.0, 0.0)
        }
        Err(_) => (0.0, 0.0),
    }
}

/// Check market resolution via Gamma API.
async fn fetch_resolution(http: &reqwest::Client, slug: &str) -> String {
    let (up, down) = fetch_market_prices(http, slug).await;
    if up > 0.9 { "UP".to_string() }
    else if down > 0.9 { "DOWN".to_string() }
    else { String::new() }
}

async fn send_discord(result: &str, slug: &str, pnl: f64, balance: f64,
                      direction: &str, shares: f64, diff: f64, hedge_filled: bool) {
    let url = match std::env::var("DISCORD_WEBHOOK_LAG")
        .or_else(|_| std::env::var("DISCORD_WEBHOOK_PENNY")) {
        Ok(u) => u, Err(_) => return,
    };
    let color = if pnl > 0.0 { 0x2ecc71 } else if pnl < 0.0 { 0xe74c3c } else { 0x3498db };
    let hedge_str = if hedge_filled { "✓ hedge" } else { "no hedge" };
    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("Lag | {} | ${:+.2}", result, pnl),
            "fields": [
                { "name": "Market", "value": slug, "inline": false },
                { "name": "Direction", "value": format!("{} {:.0}sh", direction, shares), "inline": true },
                { "name": "CB Diff", "value": format!("${:+.0}", diff), "inline": true },
                { "name": "Hedge", "value": hedge_str, "inline": true },
                { "name": "Balance", "value": format!("${:.2}", balance), "inline": true },
            ],
            "color": color,
            "footer": { "text": "lag-coinbase-bot" },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });
    let _ = reqwest::Client::new().post(&url).json(&payload)
        .timeout(std::time::Duration::from_secs(3)).send().await;
}

fn log_trade(slug: &str, direction: &str, price: f64, shares: f64, seconds_left: i64,
             bin_diff: f64, latency_ms: u128, status: &str) {
    let exists = std::path::Path::new(LOG_FILE).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(LOG_FILE)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,direction,price,shares,seconds_left,bin_diff,latency_ms,status");
        }
        let _ = writeln!(file, "{},{},{},{:.3},{:.1},{},{:.2},{},{}",
            Utc::now().to_rfc3339(), slug, direction, price, shares,
            seconds_left, bin_diff, latency_ms, status);
    }
}

fn log_price(slug: &str, seconds_left: i64, btc_bin: f64, bin_open: f64, bin_diff: f64,
             mkt_up: f64, mkt_down: f64, bin_says: &str) {
    let exists = std::path::Path::new(PRICE_LOG).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(PRICE_LOG)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,seconds_left,btc_bin,bin_open,bin_diff,mkt_up,mkt_down,bin_says");
        }
        let _ = writeln!(file, "{},{},{},{:.2},{:.2},{:.2},{:.4},{:.4},{}",
            Utc::now().to_rfc3339(), slug, seconds_left, btc_bin, bin_open,
            bin_diff, mkt_up, mkt_down, bin_says);
    }
}

pub async fn run_lag_bot(clob: &ClobClient, coinbase: SharedCoinbaseState, dry_run: bool) {
    let http = reqwest::Client::new();

    let trade_size: f64 = std::env::var("LAG_TRADE_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5.0);

    let bid_price: f64 = std::env::var("LAG_BID_PRICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(BID_PRICE);

    tracing::info!("=== BTC 5-Min Coinbase Lead Signal Bot (bid mode) ===");
    tracing::info!("  MinDiff=${:.0}, BidPrice=${:.2}, TradeSize=${:.0}", MIN_DIFF, bid_price, trade_size);
    tracing::info!("  Window: {}s-{}s, cancel at {}s, dry_run={}", ENTRY_START, ENTRY_END, CANCEL_AT, dry_run);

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

        // Wait until entry window approaches
        let entry_buffer = 30;
        if remaining > ENTRY_START + entry_buffer {
            let wait = (remaining - ENTRY_START - entry_buffer) as u64;
            tracing::info!("{} — waiting {}s until entry window...", market.title, wait);
            tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
            continue;
        }

        // Get candle open from Coinbase period anchors
        let candle_start_ts = {
            let ts = Utc::now().timestamp();
            (ts / 300) * 300
        };

        let cb_open = get_coinbase_candle_open(&coinbase, candle_start_ts).await;
        if cb_open < 1000.0 {
            // Fallback: use current mid as approximate open
            let (mid, healthy) = get_coinbase_mid(&coinbase).await;
            if !healthy || mid < 1000.0 {
                tracing::warn!("Coinbase not healthy or no price, retrying...");
                tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                continue;
            }
            tracing::debug!("No 5m anchor, using current mid ${:.2} as fallback", mid);
            match scan_and_bid(&market, clob, &coinbase, &http, dry_run, mid, trade_size, bid_price).await {
                Ok(_) => {}
                Err(e) => tracing::warn!("Scan error: {e}"),
            }
        } else {
            tracing::info!("{} — CB open=${:.2}, scanning...", market.title, cb_open);
            match scan_and_bid(&market, clob, &coinbase, &http, dry_run, cb_open, trade_size, bid_price).await {
                Ok(_) => {}
                Err(e) => tracing::warn!("Scan error: {e}"),
            }
        }

        // Wait for this candle to finish before looking at next
        let remaining = market.end_ts - Utc::now().timestamp();
        if remaining > 0 {
            tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 5)).await;
        } else {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        }
    }
}

const PENNY_PRICE: f64 = 0.01;
const PENNY_SHARES: f64 = 10.0;

/// Scan for Coinbase lead signal, post resting bid + penny hedge, monitor fill, redeem.
async fn scan_and_bid(
    market: &Btc5mMarket,
    clob: &ClobClient,
    coinbase: &SharedCoinbaseState,
    http: &reqwest::Client,
    dry_run: bool,
    cb_open: f64,
    trade_size: f64,
    bid_price: f64,
) -> Result<()> {
    let mut order_id: Option<String> = None;
    let mut hedge_order_id: Option<String> = None;
    let mut order_direction: Option<String> = None;
    let mut order_price: f64 = 0.0;
    let mut order_shares: f64 = 0.0;
    let mut last_bin_diff: f64 = 0.0;
    let mut bid_placed = false;

    // Phase 1: Wait for signal, then post bid
    loop {
        let now = Utc::now().timestamp();
        let remaining = market.end_ts - now;

        if remaining < ENTRY_END {
            break;
        }
        if bid_placed {
            break;
        }

        // Read Coinbase mid-price (instant — no REST call)
        let (cb_mid, healthy) = get_coinbase_mid(coinbase).await;
        if !healthy || cb_mid < 1000.0 {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            continue;
        }

        let bin_diff = cb_mid - cb_open;
        last_bin_diff = bin_diff;
        let bin_direction = if bin_diff > 0.0 { "UP" } else { "DOWN" };

        if remaining > ENTRY_START {
            tokio::time::sleep(std::time::Duration::from_secs(POLL_INTERVAL)).await;
            continue;
        }

        if bin_diff.abs() < MIN_DIFF {
            if remaining % 30 < POLL_INTERVAL as i64 {
                tracing::debug!("  {}s | CB diff=${:+.0} (need ${:.0}+)", remaining, bin_diff, MIN_DIFF);
            }
            tokio::time::sleep(std::time::Duration::from_secs(POLL_INTERVAL)).await;
            continue;
        }

        // Strong signal! Determine bid price
        // Check what the current best bid is to avoid being behind the queue
        let correct_token = if bin_direction == "UP" { &market.token_up } else { &market.token_down };
        let current_best_bid = clob.get_best_bid(correct_token).await.unwrap_or(None).unwrap_or(0.0);

        // Our bid: use configured price, but bump to 1 cent above current best bid if needed
        let our_bid = if current_best_bid >= bid_price && current_best_bid < MAX_BID {
            // Outbid by 1 cent to get priority
            let bumped = ((current_best_bid + 0.01) * 100.0).round() / 100.0;
            bumped.min(MAX_BID)
        } else {
            bid_price
        };

        // Check balance
        let balance = clob.get_usdc_balance().await.unwrap_or(0.0);
        if balance < MIN_BALANCE {
            tracing::warn!("  Balance too low: ${:.2}", balance);
            log_trade(&market.slug, bin_direction, our_bid, 0.0, remaining, bin_diff, 0, "LOW_BALANCE");
            break;
        }

        let notional = trade_size.min(balance - 0.50);
        let shares = (notional / our_bid).floor().max(5.0);

        tracing::info!("  {}s | SIGNAL {} | BIN diff=${:+.0} | posting BID ${:.2} x {:.0} shares (best_bid=${:.2})",
            remaining, bin_direction, bin_diff, our_bid, shares, current_best_bid);

        log_price(&market.slug, remaining, cb_mid, cb_open, bin_diff, 0.0, 0.0, bin_direction);

        // Hedge token is the opposite side
        let hedge_side = if bin_direction == "UP" { "DOWN" } else { "UP" };
        let hedge_token = if bin_direction == "UP" { &market.token_down } else { &market.token_up };

        if dry_run {
            tracing::info!("  DRY RUN — would bid {} {:.0} shares @ ${:.2} + hedge {} {:.0} @ ${:.2}",
                bin_direction, shares, our_bid, hedge_side, PENNY_SHARES, PENNY_PRICE);
            log_trade(&market.slug, bin_direction, our_bid, shares, remaining, bin_diff, 0, "DRY_BID");
            log_trade(&market.slug, hedge_side, PENNY_PRICE, PENNY_SHARES, remaining, bin_diff, 0, "DRY_HEDGE");
            bid_placed = true;
            order_direction = Some(bin_direction.to_string());
            order_price = our_bid;
            order_shares = shares;
            break;
        }

        // Place GTC resting bid on correct side
        let t0 = Instant::now();
        match clob.place_order(
            correct_token, our_bid, shares,
            OrderSide::Buy, OrderType::Gtc, false, market.fee_rate,
        ).await {
            Ok(resp) => {
                let ms = t0.elapsed().as_millis();
                tracing::info!("  BID {} @ ${:.2}: {} status={} filled={:.1} | {}ms",
                    bin_direction, our_bid, resp.order_id, resp.status, resp.shares_filled, ms);

                order_id = Some(resp.order_id.clone());
                order_direction = Some(bin_direction.to_string());
                order_price = our_bid;
                order_shares = shares;
                bid_placed = true;

                log_trade(&market.slug, bin_direction, our_bid, shares,
                    remaining, bin_diff, ms, &format!("BID_{}", resp.status));
            }
            Err(e) => {
                let ms = t0.elapsed().as_millis();
                tracing::warn!("  BID error: {} | {}ms", e, ms);
                log_trade(&market.slug, bin_direction, our_bid, shares,
                    remaining, bin_diff, ms, &format!("BID_ERROR: {}", e));
            }
        }

        // Place penny hedge on opposite side (GTC, rests on book)
        // Check marketable: if there are asks at $0.01, our bid would cross
        let hedge_ask = clob.get_ask_book(hedge_token).await
            .unwrap_or(None)
            .map(|(p, _)| p)
            .unwrap_or(f64::INFINITY);

        if hedge_ask <= PENNY_PRICE {
            tracing::info!("  HEDGE {} — ask=${:.2}, would be marketable, skipping", hedge_side, hedge_ask);
            log_trade(&market.slug, hedge_side, PENNY_PRICE, PENNY_SHARES,
                remaining, bin_diff, 0, "HEDGE_BLOCKED_MARKETABLE");
        } else {
            match clob.place_order(
                hedge_token, PENNY_PRICE, PENNY_SHARES,
                OrderSide::Buy, OrderType::Gtc, false, market.fee_rate,
            ).await {
                Ok(resp) => {
                    tracing::info!("  HEDGE {} @ ${:.2}: {} status={}", hedge_side, PENNY_PRICE, resp.order_id, resp.status);
                    hedge_order_id = Some(resp.order_id.clone());
                    log_trade(&market.slug, hedge_side, PENNY_PRICE, PENNY_SHARES,
                        remaining, bin_diff, 0, &format!("HEDGE_{}", resp.status));
                }
                Err(e) => {
                    tracing::warn!("  HEDGE error: {}", e);
                    log_trade(&market.slug, hedge_side, PENNY_PRICE, PENNY_SHARES,
                        remaining, bin_diff, 0, &format!("HEDGE_ERROR: {}", e));
                }
            }
        }
        break;
    }

    // Helper: cancel hedge order if it exists
    let cancel_hedge = |hedge_id: &Option<String>| {
        hedge_id.clone()
    };

    // Phase 2: Monitor bid, check direction hasn't flipped, cancel if needed
    if let Some(ref oid) = order_id {
        let direction = order_direction.as_deref().unwrap_or("?");
        let correct_token = if direction == "UP" { &market.token_up } else { &market.token_down };

        loop {
            let remaining = market.end_ts - Utc::now().timestamp();

            // Cancel unfilled main bid near resolution
            if remaining <= CANCEL_AT {
                let (token_bal, _) = clob.get_balance_allowance(correct_token).await.unwrap_or((0.0, 0.0));
                if token_bal < 0.1 {
                    tracing::info!("  {}s | Cancelling unfilled bid", remaining);
                    let _ = clob.cancel_order(oid).await;
                    // Also cancel hedge
                    if let Some(ref hid) = hedge_order_id {
                        tracing::info!("  Cancelling hedge order");
                        let _ = clob.cancel_order(hid).await;
                    }
                    log_trade(&market.slug, direction, order_price, order_shares,
                        remaining, last_bin_diff, 0, "CANCELLED_UNFILLED");
                    return Ok(());
                }
                break; // main bid filled, proceed to resolution
            }

            // Cancel both if direction flipped
            let (cb_mid, _) = get_coinbase_mid(coinbase).await;
            if cb_mid > 1000.0 {
                let bin_diff = cb_mid - cb_open;
                last_bin_diff = bin_diff;
                let current_dir = if bin_diff > 0.0 { "UP" } else { "DOWN" };

                if current_dir != direction && bin_diff.abs() > 25.0 {
                    tracing::warn!("  {}s | Direction FLIPPED to {} (diff=${:+.0}), cancelling",
                        remaining, current_dir, bin_diff);
                    let _ = clob.cancel_order(oid).await;
                    if let Some(ref hid) = hedge_order_id {
                        let _ = clob.cancel_order(hid).await;
                    }
                    log_trade(&market.slug, direction, order_price, order_shares,
                        remaining, bin_diff, 0, &format!("CANCELLED_FLIP_{}", current_dir));
                    return Ok(());
                }
            }

            // Check if main bid got filled
            let (token_bal, _) = clob.get_balance_allowance(correct_token).await.unwrap_or((0.0, 0.0));
            if token_bal > 0.1 {
                tracing::info!("  {}s | BID FILLED! {:.1} tokens held", remaining, token_bal);
                order_shares = token_bal;

                // Place take-profit sell at $0.95
                if !dry_run {
                    let tp_price = 0.95;
                    match clob.place_order(
                        correct_token, tp_price, token_bal,
                        OrderSide::Sell, OrderType::Gtc, false, market.fee_rate,
                    ).await {
                        Ok(resp) => {
                            tracing::info!("  TP SELL {:.1}@${:.2}: {} status={}",
                                token_bal, tp_price, resp.order_id, resp.status);
                            log_trade(&market.slug, direction, tp_price, token_bal,
                                remaining, last_bin_diff, 0, &format!("TP_SELL_{}", resp.status));
                        }
                        Err(e) => {
                            tracing::warn!("  TP sell error: {}", e);
                        }
                    }
                }

                break;
            }

            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
        }
    }

    // Phase 3: Wait for resolution
    let remaining = market.end_ts - Utc::now().timestamp();
    if remaining > 0 {
        tracing::info!("  Waiting {}s for resolution...", remaining);
        tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 5)).await;
    }

    // Determine winner from Coinbase
    let (btc_close, _) = get_coinbase_mid(coinbase).await;
    let close_diff = btc_close - cb_open;
    let actual_winner = if close_diff > 0.0 { "UP" } else { "DOWN" };
    tracing::info!("  Resolution: CB close=${:.0} diff=${:+.0} → {} won",
        btc_close, close_diff, actual_winner);

    // Phase 4: Check fills and redeem (both main + hedge)
    if let Some(ref oid) = order_id {
        let direction = order_direction.as_deref().unwrap_or("?");
        let hedge_side = if direction == "UP" { "DOWN" } else { "UP" };
        let filled_token = if direction == "UP" { &market.token_up } else { &market.token_down };
        let hedge_token = if direction == "UP" { &market.token_down } else { &market.token_up };

        // Check main order
        let matched_shares = match clob.get_order(oid).await {
            Ok(order) => {
                let matched: f64 = order.get("size_matched")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                let status = order.get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                tracing::info!("  Main order status={} matched={:.1}", status, matched);
                matched
            }
            Err(e) => {
                tracing::warn!("  Order check error: {}", e);
                0.0
            }
        };

        let (token_bal, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
        let main_filled = token_bal > 0.1 || matched_shares > 0.1;

        // Check hedge
        let (hedge_bal, _) = clob.get_balance_allowance(hedge_token).await.unwrap_or((0.0, 0.0));
        let hedge_filled = hedge_bal > 0.1;

        tracing::info!("  Main: {:.1} tokens (filled={}) | Hedge: {:.1} tokens (filled={})",
            token_bal, main_filled, hedge_bal, hedge_filled);

        if hedge_filled {
            log_trade(&market.slug, hedge_side, PENNY_PRICE, hedge_bal,
                0, last_bin_diff, 0, "HEDGE_FILLED");
        }

        if main_filled || hedge_filled {
            let actual_shares = if token_bal > 0.1 { token_bal } else { matched_shares };
            let won = direction == actual_winner;

            if main_filled && hedge_filled {
                tracing::info!("  BOTH FILLED! Main {} {:.1}@${:.2} + Hedge {} {:.1}@${:.2} — guaranteed profit",
                    direction, actual_shares, order_price, hedge_side, hedge_bal, PENNY_PRICE);
            } else if main_filled {
                if won {
                    tracing::info!("  {} FILLED & WON! {:.1} shares @ ${:.2}", direction, actual_shares, order_price);
                } else {
                    tracing::info!("  {} FILLED but LOST. {:.1} shares @ ${:.2}", direction, actual_shares, order_price);
                }
            } else {
                // Only hedge filled
                let hedge_won = hedge_side == actual_winner;
                if hedge_won {
                    tracing::info!("  HEDGE {} FILLED & WON! {:.1} shares @ ${:.2}", hedge_side, hedge_bal, PENNY_PRICE);
                } else {
                    tracing::info!("  HEDGE {} FILLED but LOST. {:.1} shares @ ${:.2}", hedge_side, hedge_bal, PENNY_PRICE);
                }
            }

            tokio::time::sleep(std::time::Duration::from_secs(15)).await;
            let bal_before = clob.get_usdc_balance().await.unwrap_or(0.0);

            let rlr_key = match std::env::var("RELAYER_API_KEY") {
                Ok(k) => k,
                Err(_) => {
                    tracing::info!("  No RELAYER_API_KEY, skipping redemption");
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
                    Err(e) => {
                        tracing::warn!("  Relayer error: {}", e);
                        break;
                    }
                }

                tokio::time::sleep(std::time::Duration::from_secs(60)).await;

                // Check if both tokens are cleared
                let (tb_main, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
                let (tb_hedge, _) = clob.get_balance_allowance(hedge_token).await.unwrap_or((0.0, 0.0));
                if tb_main < 0.1 && tb_hedge < 0.1 {
                    let bal_after = clob.get_usdc_balance().await.unwrap_or(0.0);
                    let redeemed = bal_after - bal_before;
                    let status = if redeemed > 0.5 {
                        format!("WIN +${:.2}", redeemed)
                    } else {
                        format!("LOSS (redeemed ${:.2})", redeemed)
                    };
                    let pnl = redeemed;
                    let result_str = if redeemed > 0.5 { "WIN" } else { "LOSS" };
                    tracing::info!("  {} — ${:.2} → ${:.2}", result_str, bal_before, bal_after);
                    log_trade(&market.slug, direction, order_price, actual_shares,
                        0, last_bin_diff, 0, &format!("{}_{:+.2}", result_str, pnl));
                    send_discord(result_str, &market.slug, pnl, bal_after,
                        direction, actual_shares, last_bin_diff, hedge_filled).await;
                    break;
                }
                tracing::warn!("  Still tokens after attempt {}/5 (main={:.1} hedge={:.1})",
                    attempt, tb_main, tb_hedge);
            }
        } else {
            tracing::info!("  NOT FILLED — neither bid matched");
            // Cancel hedge if still open
            if let Some(ref hid) = hedge_order_id {
                let _ = clob.cancel_order(hid).await;
            }
            log_trade(&market.slug, direction, order_price, order_shares,
                0, last_bin_diff, 0, "NOT_FILLED");

            if direction == actual_winner {
                tracing::warn!("  MISSED WIN! {} won — bid didn't fill", direction);
            }
        }
    } else if !bid_placed {
        tracing::debug!("  No signal — BIN diff=${:+.0} (need ${:.0}+)", last_bin_diff, MIN_DIFF);
    } else if let Some(ref direction) = order_direction {
        // Dry run result
        if direction == actual_winner {
            let pnl = (1.0 - order_price) * order_shares;
            tracing::info!("  DRY RUN WIN! {} won — would have made ${:.2}", direction, pnl);
            log_trade(&market.slug, direction, order_price, order_shares,
                0, last_bin_diff, 0, &format!("DRY_WIN_+${:.2}", pnl));
        } else {
            let pnl = order_price * order_shares;
            tracing::info!("  DRY RUN LOSS. {} won, we had {} — would have lost ${:.2}",
                actual_winner, direction, pnl);
            log_trade(&market.slug, direction, order_price, order_shares,
                0, last_bin_diff, 0, &format!("DRY_LOSS_-${:.2}", pnl));
        }
    }

    Ok(())
}
