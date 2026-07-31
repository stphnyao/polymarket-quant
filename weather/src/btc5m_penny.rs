//! BTC 5-minute Penny-Leg trading bot.
//!
//! Strategy: Buy the LOSING side at $0.01 in the last 45-10 seconds
//! of each 5-minute candle. If the market reverses, we win 100:1.
//! Expected reversal rate ~2-5%, vs 1% implied by $0.01 price.

use anyhow::Result;
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use std::time::Instant;
use tokio_tungstenite::tungstenite::Message as WsMessage;

use crate::clob::{ClobClient, OrderSide, OrderType};

const WS_URL: &str = "wss://ws-subscriptions-clob.polymarket.com/ws/market";
const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";
const PENNY_PRICE: f64 = 0.01;
const MIN_LEADER_PRICE: f64 = 0.80;  // leader must be >= this (clear direction)
const MAX_LOSER_PRICE: f64 = 0.03;   // loser ask must be <= this
const MAX_BTC_DIFF: f64 = 25.0;      // only buy pennies when BTC is < $25 from candle open
const SHARES_PER_BET: f64 = 10.0;    // 10 shares × $0.01 = $0.10 per bet
const WATCH_SECONDS: i64 = 60;       // connect WS 60s before end
const PLACE_START: i64 = 45;         // start placing at 45s before end
const PLACE_END: i64 = 1;            // place all the way to 1s before end
const MIN_BALANCE: f64 = 0.50;       // don't trade if balance below this
const LOG_FILE: &str = "/opt/polymarket-weather/penny_log.csv";
const PRICE_LOG: &str = "/opt/polymarket-weather/penny_prices.csv";
const BOOK_LOG: &str = "/opt/polymarket-weather/btc_5m_book.csv";
const CHAINLINK_BTC_USD: &str = "0xc907E116054Ad103354f2D350FD2514433D57F6f";
const POLYGON_RPC: &str = "https://1rpc.io/matic";

#[derive(Debug, Clone)]
pub struct Btc5mMarket {
    pub slug: String,
    pub condition_id: String,
    pub token_up: String,
    pub token_down: String,
    pub end_ts: i64,
    pub fee_rate: u32,
    pub title: String,
}

async fn send_discord(direction: &str, price: f64, shares: f64, remaining: i64, status: &str, slug: &str) {
    let webhook_url = match std::env::var("DISCORD_WEBHOOK_PENNY") {
        Ok(url) => url,
        Err(_) => return,
    };

    let color = if status.contains("WIN") { 0x2ecc71 }
        else if status.contains("LOSS") || status.contains("SKIP") { 0xe74c3c }
        else { 0x3498db };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("Penny {} | {}", direction, status),
            "fields": [
                { "name": "Market", "value": slug, "inline": false },
                { "name": "Price", "value": format!("${:.2}", price), "inline": true },
                { "name": "Shares", "value": format!("{:.0}", shares), "inline": true },
                { "name": "Time Left", "value": format!("{}s", remaining), "inline": true },
            ],
            "color": color,
            "footer": { "text": "penny-leg-bot" },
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

fn current_5m_slug() -> String {
    let ts = Utc::now().timestamp();
    let current_5m = (ts / 300) * 300;
    format!("btc-updown-5m-{}", current_5m)
}

pub async fn get_current_market(http: &reqwest::Client) -> Result<Option<Btc5mMarket>> {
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

async fn fetch_btc_binance(http: &reqwest::Client) -> f64 {
    let resp = http
        .get("https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT")
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await;
    match resp {
        Ok(r) => {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                v.get("price")
                    .and_then(|p| p.as_str().and_then(|s| s.parse().ok()))
                    .unwrap_or(0.0)
            } else { 0.0 }
        }
        Err(_) => 0.0,
    }
}

async fn fetch_btc_chainlink(http: &reqwest::Client) -> f64 {
    let payload = serde_json::json!({
        "jsonrpc": "2.0",
        "method": "eth_call",
        "params": [{"to": CHAINLINK_BTC_USD, "data": "0xfeaf968c"}, "latest"],
        "id": 1
    });
    let resp = http.post(POLYGON_RPC).json(&payload)
        .timeout(std::time::Duration::from_secs(2))
        .send().await;
    match resp {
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

fn log_trade(slug: &str, direction: &str, price: f64, shares: f64, seconds_left: i64, latency_ms: u128, status: &str) {
    let exists = std::path::Path::new(LOG_FILE).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(LOG_FILE)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,direction,price,shares,seconds_left,latency_ms,status");
        }
        let _ = writeln!(file, "{},{},{},{:.3},{},{},{},{}", Utc::now().to_rfc3339(),
            slug, direction, price, shares, seconds_left, latency_ms, status);
    }
}

/// Fetch full order book (bids + asks) via REST.
async fn fetch_book(http: &reqwest::Client, token_id: &str) -> (Vec<(f64, f64)>, Vec<(f64, f64)>) {
    let resp = http.get("https://clob.polymarket.com/book")
        .query(&[("token_id", token_id)])
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await;

    match resp {
        Ok(r) => {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                let parse = |key: &str| -> Vec<(f64, f64)> {
                    v.get(key).and_then(|a| a.as_array()).map(|arr| {
                        arr.iter().filter_map(|l| {
                            let p = l.get("price").and_then(|p| p.as_str().and_then(|s| s.parse().ok()))?;
                            let s = l.get("size").and_then(|s| s.as_str().and_then(|s| s.parse().ok()))?;
                            Some((p, s))
                        }).collect()
                    }).unwrap_or_default()
                };
                (parse("bids"), parse("asks"))
            } else { (vec![], vec![]) }
        }
        Err(_) => (vec![], vec![]),
    }
}

fn log_book(slug: &str, seconds_left: i64,
    up_bids: &[(f64, f64)], up_asks: &[(f64, f64)],
    down_bids: &[(f64, f64)], down_asks: &[(f64, f64)],
) {
    let exists = std::path::Path::new(BOOK_LOG).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(BOOK_LOG)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,seconds_left,side,best_bid,best_ask,bid_depth_5c,ask_depth_5c,bid_levels,ask_levels");
        }

        for (side, bids, asks) in [("UP", up_bids, up_asks), ("DOWN", down_bids, down_asks)] {
            let best_bid = bids.iter().map(|l| l.0).fold(0.0_f64, f64::max);
            let best_ask = asks.iter().map(|l| l.0).fold(f64::INFINITY, f64::min);
            let best_ask_display = if best_ask == f64::INFINITY { 0.0 } else { best_ask };

            // Depth within 5 cents of best
            let bid_depth: f64 = bids.iter()
                .filter(|l| l.0 >= best_bid - 0.05)
                .map(|l| l.1).sum();
            let ask_depth: f64 = asks.iter()
                .filter(|l| best_ask != f64::INFINITY && l.0 <= best_ask + 0.05)
                .map(|l| l.1).sum();

            let _ = writeln!(file, "{},{},{},{},{:.3},{:.3},{:.1},{:.1},{},{}",
                Utc::now().to_rfc3339(), slug, seconds_left, side,
                best_bid, best_ask_display, bid_depth, ask_depth,
                bids.len(), asks.len());
        }
    }
}

fn log_prices(slug: &str, seconds_left: i64, up_ask: f64, down_ask: f64, btc_binance: f64, btc_chainlink: f64) {
    let exists = std::path::Path::new(PRICE_LOG).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true).append(true).open(PRICE_LOG)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,seconds_left,up_ask,down_ask,leader,leader_price,btc_binance,btc_chainlink");
        }
        let (leader, lp) = if up_ask >= down_ask { ("UP", up_ask) } else { ("DOWN", down_ask) };
        let _ = writeln!(file, "{},{},{},{:.3},{:.3},{},{:.3},{:.2},{:.2}",
            Utc::now().to_rfc3339(), slug, seconds_left, up_ask, down_ask, leader, lp, btc_binance, btc_chainlink);
    }
}

/// Check market resolution via Gamma API. Returns "UP" or "DOWN" or "" if unresolved.
async fn fetch_resolution(http: &reqwest::Client, slug: &str) -> String {
    let url = format!("{}/events?slug={}", GAMMA_BASE, slug);
    let resp = http.get(&url).timeout(std::time::Duration::from_secs(5)).send().await;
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
                                    if up_p > 0.9 { return "UP".to_string(); }
                                    if down_p > 0.9 { return "DOWN".to_string(); }
                                }
                            }
                        }
                    }
                }
            }
            String::new()
        }
        Err(_) => String::new(),
    }
}

pub async fn run_penny_bot(clob: &ClobClient, dry_run: bool) {
    let http = reqwest::Client::new();

    tracing::info!("=== BTC 5-Min Penny-Leg Bot ===");
    tracing::info!("  Penny: ${:.2}, Shares: {}, Leader: ${:.2}, MaxDiff: ${:.0}, Window: {}s-{}s",
        PENNY_PRICE, SHARES_PER_BET, MIN_LEADER_PRICE, MAX_BTC_DIFF, PLACE_START, PLACE_END);
    tracing::info!("  Dry run: {}", dry_run);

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

        // Wait until WATCH_SECONDS before end
        if remaining > WATCH_SECONDS + 2 {
            // Fetch Chainlink price early as candle open reference
            let cl_open = fetch_btc_chainlink(&http).await;
            let wait = (remaining - WATCH_SECONDS - 1) as u64;
            tracing::info!("{} — CL open=${:.2}, waiting {}s...", market.title, cl_open, wait);
            tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
            continue;
        }

        // Fetch Chainlink open ref before connecting WS
        let candle_open_cl = fetch_btc_chainlink(&http).await;
        tracing::info!("{} — CL open=${:.2}, connecting WS with {}s left...",
            market.title, candle_open_cl, remaining);

        match watch_and_trade(&market, clob, dry_run, candle_open_cl).await {
            Ok(_) => {}
            Err(e) => tracing::warn!("Watch error: {e}"),
        }

        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
    }
}

async fn watch_and_trade(
    market: &Btc5mMarket,
    clob: &ClobClient,
    dry_run: bool,
    candle_open_cl: f64,
) -> Result<()> {
    // Connect websocket
    let (ws_stream, _) = tokio_tungstenite::connect_async(WS_URL).await?;
    let (mut ws_write, mut ws_read) = ws_stream.split();

    let sub = serde_json::json!({
        "assets_ids": [market.token_up, market.token_down],
        "type": "market",
    });
    ws_write.send(WsMessage::Text(sub.to_string().into())).await?;

    let price_http = reqwest::Client::new();
    tracing::info!("  WS connected | CL open=${:.2}", candle_open_cl);

    let mut up_price: f64 = 0.0;
    let mut down_price: f64 = 0.0;
    let mut up_bids: Vec<(f64, f64)> = Vec::new(); // (price, size)
    let mut up_asks: Vec<(f64, f64)> = Vec::new();
    let mut down_bids: Vec<(f64, f64)> = Vec::new();
    let mut down_asks: Vec<(f64, f64)> = Vec::new();
    let mut ordered = false;
    let mut order_id: Option<String> = None;
    let mut order_side: Option<String> = None;
    let mut last_log = Instant::now();

    // Ping task
    let ping_handle = tokio::spawn({
        let mut ws_write = ws_write;
        async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                if ws_write.send(WsMessage::Text("PING".into())).await.is_err() {
                    break;
                }
            }
        }
    });

    // Watch loop
    let timeout_secs = (market.end_ts - Utc::now().timestamp() + 3).max(1) as u64;
    let watch_result = tokio::time::timeout(
        std::time::Duration::from_secs(timeout_secs),
        async {
            while let Some(msg_result) = ws_read.next().await {
                let msg = match msg_result {
                    Ok(m) => m,
                    Err(e) => {
                        tracing::warn!("  WS error: {}", e);
                        break;
                    }
                };

                let text = match &msg {
                    WsMessage::Text(t) => t.to_string(),
                    WsMessage::Ping(_) | WsMessage::Pong(_) => continue,
                    WsMessage::Close(_) => break,
                    _ => continue,
                };

                if text == "PONG" { continue; }

                let remaining = market.end_ts - Utc::now().timestamp();
                if remaining < -3 { break; }

                // Parse message
                let v: serde_json::Value = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(_) => continue,
                };

                let event_type = v.get("event_type").and_then(|e| e.as_str()).unwrap_or("");
                let asset_id = v.get("asset_id").and_then(|a| a.as_str()).unwrap_or("");

                match event_type {
                    "last_trade_price" => {
                        if let Some(price) = v.get("price")
                            .and_then(|p| p.as_str().and_then(|s| s.parse::<f64>().ok())
                                .or_else(|| p.as_f64()))
                        {
                            if asset_id == market.token_up { up_price = price; }
                            else if asset_id == market.token_down { down_price = price; }
                        }
                    }
                    "book" => {
                        if let Some(mkt) = v.get("market") {
                            let parse_levels = |arr: &[serde_json::Value]| -> Vec<(f64, f64)> {
                                arr.iter().filter_map(|l| {
                                    let p = l.get("price").and_then(|p| p.as_str().and_then(|s| s.parse().ok()))?;
                                    let s = l.get("size").and_then(|s| s.as_str().and_then(|s| s.parse().ok()))?;
                                    Some((p, s))
                                }).collect()
                            };

                            if let Some(asks) = mkt.get("asks").and_then(|a| a.as_array()) {
                                let levels = parse_levels(asks);
                                let best = levels.iter().map(|l| l.0).fold(f64::INFINITY, f64::min);
                                if asset_id == market.token_up {
                                    up_asks = levels;
                                    if best < f64::INFINITY { up_price = best; }
                                } else if asset_id == market.token_down {
                                    down_asks = levels;
                                    if best < f64::INFINITY { down_price = best; }
                                }
                            }
                            if let Some(bids) = mkt.get("bids").and_then(|b| b.as_array()) {
                                let levels = parse_levels(bids);
                                if asset_id == market.token_up {
                                    up_bids = levels;
                                } else if asset_id == market.token_down {
                                    down_bids = levels;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // Log prices and order book every 1s in last 10s, every 3s otherwise
                let log_interval = 1;
                if last_log.elapsed().as_secs() >= log_interval && (up_price > 0.001 || down_price > 0.001) {
                    // Fetch BTC prices + order book
                    let (btc_bin, btc_cl, up_book, down_book) = tokio::join!(
                        fetch_btc_binance(&price_http),
                        fetch_btc_chainlink(&price_http),
                        fetch_book(&price_http, &market.token_up),
                        fetch_book(&price_http, &market.token_down),
                    );
                    log_prices(&market.slug, remaining, up_price, down_price, btc_bin, btc_cl);
                    log_book(&market.slug, remaining,
                        &up_book.0, &up_book.1,
                        &down_book.0, &down_book.1);

                    if remaining <= PLACE_START {
                        tracing::info!("  {}s | UP=${:.3} DOWN=${:.3}", remaining, up_price, down_price);
                    }
                    last_log = Instant::now();
                }

                // Place penny order in the [PLACE_START, PLACE_END] window
                if !ordered && remaining <= PLACE_START && remaining >= PLACE_END {
                    // Determine leader and loser
                    let (leader_price, loser_price, loser_side, loser_token) = if up_price > down_price {
                        (up_price, down_price, "DOWN", &market.token_down)
                    } else {
                        (down_price, up_price, "UP", &market.token_up)
                    };

                    // Check conditions
                    if leader_price < MIN_LEADER_PRICE {
                        continue; // direction not clear enough
                    }
                    if loser_price > MAX_LOSER_PRICE {
                        continue; // loser not cheap enough
                    }

                    tracing::info!("  PENNY TRIGGER! {} at ${:.2} | leader=${:.3} loser=${:.3} | {}s left",
                        loser_side, PENNY_PRICE, leader_price, loser_price, remaining);

                    if dry_run {
                        tracing::info!("  DRY RUN — would buy {} {} shares @ ${:.2}",
                            loser_side, SHARES_PER_BET, PENNY_PRICE);
                        log_trade(&market.slug, loser_side, PENNY_PRICE, SHARES_PER_BET, remaining, 0, "DRY_RUN");
                        ordered = true;
                        break;
                    }

                    // Check balance
                    let balance = clob.get_usdc_balance().await.unwrap_or(0.0);
                    if balance < MIN_BALANCE {
                        tracing::warn!("  Balance too low: ${:.2}", balance);
                        ordered = true;
                        break;
                    }

                    // Check if our order would be marketable (loser has asks at $0.01)
                    // Use REST for accuracy — WS last_trade_price can be stale
                    let loser_ask = clob.get_ask_book(loser_token).await
                        .unwrap_or(None)
                        .map(|(p, _)| p)
                        .unwrap_or(f64::INFINITY);
                    if loser_ask <= PENNY_PRICE {
                        if remaining <= 10 {
                            tracing::info!("  BLOCKED_MARKETABLE {} ask=${:.3} | {}s left",
                                loser_side, loser_ask, remaining);
                            log_trade(&market.slug, loser_side, PENNY_PRICE, SHARES_PER_BET,
                                remaining, 0, "BLOCKED_MARKETABLE");
                            order_side = Some(loser_side.to_string());
                            ordered = true;
                            break;
                        }
                        continue; // try again, ask might disappear
                    }

                    // Place penny order (will rest on book since no ask at $0.01)
                    let t0 = Instant::now();
                    match clob.place_order(
                        loser_token, PENNY_PRICE, SHARES_PER_BET,
                        OrderSide::Buy, OrderType::Gtc, false, market.fee_rate,
                    ).await {
                        Ok(resp) => {
                            let ms = t0.elapsed().as_millis();
                            tracing::info!("  {} penny order: {} status={} | {}ms",
                                loser_side, resp.order_id, resp.status, ms);
                            order_id = Some(resp.order_id.clone());
                            order_side = Some(loser_side.to_string());
                            log_trade(&market.slug, loser_side, PENNY_PRICE, SHARES_PER_BET,
                                remaining, ms, &format!("ORDER_{}", resp.status));

                            // Sell order disabled — need to solve timing (buy fills after bids disappear)
                        }
                        Err(e) => {
                            let ms = t0.elapsed().as_millis();
                            tracing::warn!("  {} penny order error: {} | {}ms", loser_side, e, ms);
                            log_trade(&market.slug, loser_side, PENNY_PRICE, SHARES_PER_BET,
                                remaining, ms, "ERROR");
                        }
                    }
                    ordered = true;
                    break;
                }
            }
        },
    ).await;

    ping_handle.abort();

    if watch_result.is_err() {
        tracing::info!("  WS timed out");
    }

    // Log if we didn't trade
    if !ordered && (up_price > 0.001 || down_price > 0.001) {
        let remaining = market.end_ts - Utc::now().timestamp();
        tracing::info!("  No penny trigger — UP=${:.3} DOWN=${:.3}", up_price, down_price);
        log_trade(&market.slug, "NONE", up_price.max(down_price), 0.0, remaining, 0, "SKIP");
    }

    // Wait for resolution
    let remaining = market.end_ts - Utc::now().timestamp();
    if remaining > 0 {
        tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 3)).await;
    }

    // Check fills and redeem
    if let Some(oid) = &order_id {
        let side = order_side.as_deref().unwrap_or("?");
        let filled_token = if side == "UP" { &market.token_up } else { &market.token_down };

        // Check order status via CLOB API first
        let order_status = clob.get_order(oid).await;
        let matched_shares = match &order_status {
            Ok(order) => {
                let matched: f64 = order.get("size_matched")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                let status = order.get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                tracing::info!("  Order status={} matched={:.1}", status, matched);
                matched
            }
            Err(e) => {
                tracing::warn!("  Order check error: {}", e);
                0.0
            }
        };

        // Also check token balance
        let (token_bal, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
        let filled = token_bal > 0.1 || matched_shares > 0.1;

        tracing::info!("  Tokens held: {:.1} | Order matched: {:.1} | Filled: {}",
            token_bal, matched_shares, filled);

        // Note: sell fill detection happens via USDC balance change during redeem
        // We can't check token_bal=0 because redeeming also zeroes it

        if filled {
            let actual_shares = if token_bal > 0.1 { token_bal } else { matched_shares };
            tracing::info!("  {} FILLED! {:.1} shares", side, actual_shares);

            // Sell order was placed during WS loop — if it filled, USDC increased
            // We'll detect this via balance change during redeem

            // Wait for resolution to settle
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;

            let bal_before = clob.get_usdc_balance().await.unwrap_or(0.0);

            let rlr_key = match std::env::var("RELAYER_API_KEY") {
                Ok(k) => k,
                Err(_) => {
                    tracing::info!("  No RELAYER_API_KEY");
                    return Ok(());
                }
            };

            // Retry redemption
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

                let (tb, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
                if tb < 0.1 {
                    let bal_after = clob.get_usdc_balance().await.unwrap_or(0.0);
                    let redeemed = bal_after - bal_before;
                    if redeemed > 0.5 {
                        tracing::info!("  WIN! ${:.2} → ${:.2} (+${:.2})", bal_before, bal_after, redeemed);
                        log_trade(&market.slug, side, PENNY_PRICE, actual_shares, 0, 0,
                            &format!("WIN_+${:.2}", redeemed));
                        send_discord(side, PENNY_PRICE, actual_shares, 0,
                            &format!("WIN +${:.2}", redeemed), &market.slug).await;
                    } else {
                        tracing::info!("  LOSS — redeemed ${:.2} (bal ${:.2} → ${:.2})",
                            redeemed, bal_before, bal_after);
                        log_trade(&market.slug, side, PENNY_PRICE, actual_shares, 0, 0, "LOSS");
                    }
                    break;
                }
                tracing::warn!("  Still {:.1} tokens after attempt {}/5", tb, attempt);
            }
        } else {
            tracing::info!("  NOT FILLED — order not matched, no tokens held");
            log_trade(&market.slug, side, PENNY_PRICE, SHARES_PER_BET, 0, 0, "NOT_FILLED");
        }

        // Verify resolution via Gamma API
        let resolution = fetch_resolution(&price_http, &market.slug).await;
        tracing::info!("  Resolution check: {} won (our side: {})",
            resolution, side);
        if resolution == side {
            tracing::warn!("  OUR SIDE WON — verify we captured this!");
        }
    } else if let Some(ref side) = order_side {
        // BLOCKED_MARKETABLE — we wanted to trade but couldn't
        // Check resolution to see if we missed a win
        let resolution = fetch_resolution(&price_http, &market.slug).await;
        if resolution == side.as_str() {
            tracing::warn!("  MISSED WIN! {} won — blocked by marketable minimum", side);
            log_trade(&market.slug, side, PENNY_PRICE, SHARES_PER_BET, 0, 0, "MISSED_WIN");
        } else if !resolution.is_empty() {
            tracing::info!("  Blocked market resolved: {} won (we wanted {})", resolution, side);
            log_trade(&market.slug, side, PENNY_PRICE, SHARES_PER_BET, 0, 0,
                &format!("BLOCKED_RESOLVED_{}", resolution));
        }
    } else {
        // No trade attempted
        let remaining = market.end_ts - Utc::now().timestamp();
        if remaining <= 0 {
            let resolution = fetch_resolution(&price_http, &market.slug).await;
            if !resolution.is_empty() {
                tracing::debug!("  Market resolved: {} won", resolution);
            }
        }
    }

    Ok(())
}
