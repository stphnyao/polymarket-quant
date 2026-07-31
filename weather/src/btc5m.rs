//! BTC 5-minute Up/Down trading bot.
//!
//! Strategy: Watch the order book via websocket in the last 10 seconds of each
//! 5-minute candle. When a last_trade_price hits >= $0.95, immediately place a
//! $0.99 GTC limit buy on that side. Hold to resolution.

use anyhow::Result;
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use std::time::Instant;
use tokio_tungstenite::tungstenite::Message as WsMessage;

use crate::clob::{ClobClient, OrderSide, OrderType};

const WS_URL: &str = "wss://ws-subscriptions-clob.polymarket.com/ws/market";
const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";
const BUY_PRICE: f64 = 0.99;
const TRIGGER_PRICE: f64 = 0.95; // only buy when ask >= this (near-certain outcome)
const MAX_SPREAD_SUM: f64 = 1.05; // UP+DOWN must be < this (filters out one-sided spikes)
const MAX_POSITION_FRAC: f64 = 1.0 / 3.0; // use 1/3 of balance per trade
const WATCH_SECONDS: i64 = 20; // connect WS this many seconds before end
const PLACE_SECONDS: i64 = 5; // only place orders with <= this many seconds left
const LOG_FILE: &str = "/opt/polymarket-weather/btc_5m_log.csv";
const PRICE_LOG: &str = "/opt/polymarket-weather/btc_5m_prices.csv";

async fn send_discord(direction: &str, trigger_price: f64, buy_price: f64, shares: f64, remaining: i64, latency_ms: u128, status: &str, slug: &str) {
    let webhook_url = match std::env::var("DISCORD_WEBHOOK_BTC5M") {
        Ok(url) => url,
        Err(_) => return,
    };

    let color = if status.contains("ORDER") || status.contains("DRY") { 0x3498db } else { 0xe74c3c };
    let emoji = if status.contains("ORDER") { "\u{26a1}" } else if status.contains("DRY") { "\u{1f4dd}" } else { "\u{1f6a8}" };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("{} BTC 5m \u{2014} {} @ ${:.3}", emoji, direction, trigger_price),
            "fields": [
                { "name": "Market", "value": slug, "inline": false },
                { "name": "Trigger", "value": format!("${:.3}", trigger_price), "inline": true },
                { "name": "Buy Price", "value": format!("${:.2}", buy_price), "inline": true },
                { "name": "Shares", "value": format!("{:.0}", shares), "inline": true },
                { "name": "Time Left", "value": format!("{}s", remaining), "inline": true },
                { "name": "Latency", "value": format!("{}ms", latency_ms), "inline": true },
                { "name": "Status", "value": status, "inline": true },
            ],
            "color": color,
            "footer": { "text": "btc-5m-bot" },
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

#[derive(Debug, Clone)]
pub struct Btc5mMarket {
    pub slug: String,
    pub market_id: String,
    pub condition_id: String,
    pub token_up: String,
    pub token_down: String,
    pub end_ts: i64,
    pub fee_rate: u32,
    pub title: String,
}

#[derive(Debug, Deserialize)]
struct GammaEvent {
    title: Option<String>,
    markets: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct GammaMarket {
    id: Option<String>,
    #[serde(rename = "conditionId")]
    condition_id: Option<String>,
    #[serde(rename = "clobTokenIds")]
    clob_token_ids: Option<String>,
    #[serde(rename = "endDate")]
    end_date: Option<String>,
    #[serde(rename = "takerBaseFee")]
    taker_base_fee: Option<serde_json::Value>,
}

fn current_5m_slug() -> String {
    let ts = Utc::now().timestamp();
    let current_5m = (ts / 300) * 300;
    format!("btc-updown-5m-{}", current_5m)
}

pub async fn get_current_market(http: &reqwest::Client) -> Result<Option<Btc5mMarket>> {
    let slug = current_5m_slug();
    let url = format!("{}/events?slug={}", GAMMA_BASE, slug);

    let t0 = Instant::now();
    let resp: Vec<serde_json::Value> = http
        .get(&url)
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await?
        .json()
        .await?;
    let fetch_ms = t0.elapsed().as_millis();

    if resp.is_empty() {
        return Ok(None);
    }

    let event = &resp[0];
    let title = event
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let markets_val = match event.get("markets") {
        Some(v) => v,
        None => return Ok(None),
    };
    let markets: Vec<serde_json::Value> = if markets_val.is_string() {
        serde_json::from_str(markets_val.as_str().unwrap())?
    } else {
        serde_json::from_value(markets_val.clone())?
    };

    let m = &markets[0];
    let market_id = m
        .get("id")
        .and_then(|v| v.as_str().or_else(|| v.as_u64().map(|_| "")))
        .unwrap_or("")
        .to_string();
    let condition_id = m
        .get("conditionId")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let tokens_str = m
        .get("clobTokenIds")
        .and_then(|v| v.as_str())
        .unwrap_or("[]");
    let tokens: Vec<String> = serde_json::from_str(tokens_str).unwrap_or_default();

    let end_str = m
        .get("endDate")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let end_ts = chrono::DateTime::parse_from_rfc3339(end_str)
        .map(|dt| dt.timestamp())
        .unwrap_or(0);

    let fee_rate = m
        .get("takerBaseFee")
        .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
        .unwrap_or(0) as u32;

    tracing::debug!("Market fetch: {}ms | {} end_ts={}", fetch_ms, slug, end_ts);

    if tokens.len() < 2 {
        return Ok(None);
    }

    Ok(Some(Btc5mMarket {
        slug,
        market_id,
        condition_id,
        token_up: tokens[0].clone(),
        token_down: tokens[1].clone(),
        end_ts,
        fee_rate,
        title,
    }))
}

fn log_trade(
    slug: &str,
    direction: &str,
    trigger_price: f64,
    buy_price: f64,
    shares: f64,
    seconds_left: i64,
    latency_ms: u128,
    status: &str,
) {
    let exists = std::path::Path::new(LOG_FILE).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(LOG_FILE)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(
                file,
                "timestamp,slug,direction,trigger_price,buy_price,shares,seconds_left,latency_ms,status"
            );
        }
        let _ = writeln!(
            file,
            "{},{},{},{:.3},{},{},{},{},{}",
            Utc::now().to_rfc3339(),
            slug,
            direction,
            trigger_price,
            buy_price,
            shares,
            seconds_left,
            latency_ms,
            status,
        );
    }
}

fn log_prices(slug: &str, seconds_left: i64, up_ask: f64, down_ask: f64, btc_binance: f64, btc_chainlink: f64) {
    let exists = std::path::Path::new(PRICE_LOG).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(PRICE_LOG)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,seconds_left,up_ask,down_ask,leader,leader_price,btc_binance,btc_chainlink");
        }
        let (leader, leader_price) = if up_ask >= down_ask {
            ("UP", up_ask)
        } else {
            ("DOWN", down_ask)
        };
        let _ = writeln!(
            file, "{},{},{},{:.3},{:.3},{},{:.3},{:.2},{:.2}",
            Utc::now().to_rfc3339(), slug, seconds_left, up_ask, down_ask, leader, leader_price,
            btc_binance, btc_chainlink,
        );
    }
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

const RESOLUTION_LOG: &str = "/opt/polymarket-weather/btc_5m_resolutions.csv";
const CHAINLINK_BTC_USD: &str = "0xc907E116054Ad103354f2D350FD2514433D57F6f";
const POLYGON_RPC: &str = "https://1rpc.io/matic";

async fn fetch_btc_chainlink(http: &reqwest::Client) -> f64 {
    // Call latestRoundData() on Chainlink BTC/USD feed
    // Function selector: 0xfeaf968c
    let payload = serde_json::json!({
        "jsonrpc": "2.0",
        "method": "eth_call",
        "params": [{
            "to": CHAINLINK_BTC_USD,
            "data": "0xfeaf968c"
        }, "latest"],
        "id": 1
    });

    let resp = http
        .post(POLYGON_RPC)
        .json(&payload)
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await;

    match resp {
        Ok(r) => {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if let Some(result) = v.get("result").and_then(|r| r.as_str()) {
                    // latestRoundData returns (roundId, answer, startedAt, updatedAt, answeredInRound)
                    // answer is the second 32-byte word (bytes 66..130)
                    if result.len() >= 130 {
                        let answer_hex = &result[66..130];
                        if let Ok(answer) = i128::from_str_radix(answer_hex, 16) {
                            // Chainlink BTC/USD has 8 decimals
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

/// Query CTF contract for payout numerators to determine which side won.
/// Returns ("UP", "DOWN", or "UNRESOLVED") and the payout values [index0, index1].
async fn fetch_ctf_resolution(http: &reqwest::Client, condition_id: &str) -> (String, [u64; 2]) {
    let cid = if condition_id.starts_with("0x") {
        &condition_id[2..]
    } else {
        condition_id
    };

    // payoutNumerators is mapping(bytes32 => uint256[])
    // Solidity getter: payoutNumerators(bytes32, uint256) returns (uint256)
    // selector = keccak256("payoutNumerators(bytes32,uint256)")[:4]
    let selector = &alloy::primitives::keccak256(b"payoutNumerators(bytes32,uint256)")[..4];
    let sel_hex = hex::encode(selector);

    let mut payouts = [0u64; 2];
    for idx in 0..2 {
        let idx_hex = format!("{:064x}", idx);
        let data = format!("0x{}{:0>64}{}", sel_hex, cid, idx_hex);

        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "eth_call",
            "params": [{"to": "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045", "data": data}, "latest"],
            "id": 1
        });

        if let Ok(resp) = http.post(POLYGON_RPC)
            .json(&payload)
            .timeout(std::time::Duration::from_secs(3))
            .send()
            .await
        {
            if let Ok(v) = resp.json::<serde_json::Value>().await {
                if let Some(result) = v.get("result").and_then(|r| r.as_str()) {
                    if result.len() >= 66 {
                        let val_hex = &result[2..66];
                        payouts[idx] = u64::from_str_radix(val_hex.trim_start_matches('0'), 16).unwrap_or(0);
                    }
                }
            }
        }
    }

    let direction = if payouts[0] == 0 && payouts[1] == 0 {
        "UNRESOLVED".to_string()
    } else if payouts[0] > payouts[1] {
        // Index 0 = first token (UP in btc markets)
        "UP".to_string()
    } else {
        "DOWN".to_string()
    };

    (direction, payouts)
}

/// Log resolution data: candle open (Chainlink), close prices, and CTF on-chain resolution.
async fn log_resolution(http: &reqwest::Client, slug: &str, open_chainlink: f64, condition_id: &str) {
    let (close_chainlink, close_binance, (ctf_winner, ctf_payouts)) = tokio::join!(
        fetch_btc_chainlink(http),
        fetch_btc_binance(http),
        fetch_ctf_resolution(http, condition_id),
    );

    let diff = close_chainlink - open_chainlink;
    let direction = if diff > 0.0 { "UP" } else { "DOWN" };

    tracing::info!("  Resolution: open_CL=${:.2} close_CL=${:.2} close_BIN=${:.2} diff={:+.2} => {} | CTF={} payouts=[{},{}]",
        open_chainlink, close_chainlink, close_binance, diff, direction, ctf_winner, ctf_payouts[0], ctf_payouts[1]);

    let exists = std::path::Path::new(RESOLUTION_LOG).exists();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(RESOLUTION_LOG)
    {
        use std::io::Write;
        if !exists {
            let _ = writeln!(file, "timestamp,slug,open_chainlink,close_chainlink,close_binance,diff_cl,direction,ctf_winner,ctf_payout_0,ctf_payout_1");
        }
        let _ = writeln!(
            file, "{},{},{:.2},{:.2},{:.2},{:+.2},{},{},{},{}",
            Utc::now().to_rfc3339(), slug, open_chainlink, close_chainlink, close_binance,
            diff, direction, ctf_winner, ctf_payouts[0], ctf_payouts[1],
        );
    }
}

/// Collect all unredeemed positions from the last 2 hours.
async fn find_unredeemed(
    clob: &ClobClient,
    http: &reqwest::Client,
) -> Vec<(String, String, f64)> {
    // Returns: Vec<(slug, condition_id, token_balance)>
    let now = Utc::now().timestamp();
    let mut unredeemed = Vec::new();

    for i in 1..=24 {
        let past_ts = ((now - i * 300) / 300) * 300;
        let slug = format!("btc-updown-5m-{}", past_ts);

        let market = match get_market_by_slug(http, &slug).await {
            Ok(Some(m)) => m,
            _ => continue,
        };

        if market.end_ts > now {
            continue;
        }

        for (label, token_id) in [("UP", &market.token_up), ("DOWN", &market.token_down)] {
            let (balance, _) = clob.get_balance_allowance(token_id).await.unwrap_or((0.0, 0.0));
            if balance > 0.1 {
                tracing::info!("  {} {}: {:.1} tokens unredeemed", slug, label, balance);
                unredeemed.push((slug.clone(), market.condition_id.clone(), balance));
                break; // one redeem per condition_id covers both sides
            }
        }
    }

    unredeemed
}

/// On startup, scan the last 2 hours for unredeemed positions and redeem with retries.
async fn startup_redeem(clob: &ClobClient, http: &reqwest::Client) {
    let rlr_key = match std::env::var("RELAYER_API_KEY") {
        Ok(k) => k,
        Err(_) => {
            tracing::info!("  No RELAYER_API_KEY — skipping startup redemption");
            return;
        }
    };

    tracing::info!("Checking for unredeemed positions (last 2 hours)...");
    let bal_before = clob.get_usdc_balance().await.unwrap_or(0.0);
    tracing::info!("  USDC balance: ${:.2}", bal_before);

    let mut unredeemed = find_unredeemed(clob, http).await;

    if unredeemed.is_empty() {
        tracing::info!("  No unredeemed positions found");
        return;
    }

    // Retry loop: submit redeems, wait 60s, re-check, repeat up to 5 times
    for attempt in 1..=5 {
        tracing::info!("  Redeem attempt {}/5 — {} position(s) to redeem", attempt, unredeemed.len());

        for (slug, condition_id, _bal) in &unredeemed {
            match crate::simple_relayer::SimpleRelayer::new(clob.signer().clone(), &rlr_key) {
                Ok(rlr) => {
                    match rlr.redeem_positions(condition_id).await {
                        Ok(()) => tracing::info!("  Redeem submitted for {}", slug),
                        Err(e) => tracing::warn!("  Redeem error for {}: {}", slug, e),
                    }
                }
                Err(e) => tracing::warn!("  Relayer init error: {}", e),
            }
        }

        tracing::info!("  Waiting 60s for on-chain settlement...");
        tokio::time::sleep(std::time::Duration::from_secs(60)).await;

        // Re-check: are there still unredeemed tokens?
        unredeemed = find_unredeemed(clob, http).await;
        if unredeemed.is_empty() {
            break;
        }
        tracing::warn!("  Still {} unredeemed position(s), retrying...", unredeemed.len());
    }

    let bal_after = clob.get_usdc_balance().await.unwrap_or(0.0);
    tracing::info!("  USDC: ${:.2} → ${:.2} (+${:.2})", bal_before, bal_after, bal_after - bal_before);

    if !unredeemed.is_empty() {
        tracing::warn!("  {} position(s) still unredeemed after 5 attempts", unredeemed.len());
    }
}

/// Fetch a specific market by slug (used for startup redemption scan).
async fn get_market_by_slug(http: &reqwest::Client, slug: &str) -> Result<Option<Btc5mMarket>> {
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
    let market_id = m.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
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
        slug: slug.to_string(), market_id, condition_id,
        token_up: tokens[0].clone(), token_down: tokens[1].clone(),
        end_ts, fee_rate, title,
    }))
}

pub async fn run_btc5m_bot(clob: &ClobClient, dry_run: bool) {
    let http = reqwest::Client::new();

    tracing::info!("=== BTC 5-Min Bot (Rust/WebSocket) ===");
    tracing::info!("  Buy: ${:.2}, Position: {:.0}% of balance, Trigger: ${:.2}, Watch: {}s, Place: {}s",
        BUY_PRICE, MAX_POSITION_FRAC * 100.0, TRIGGER_PRICE, WATCH_SECONDS, PLACE_SECONDS);
    tracing::info!("  Dry run: {}", dry_run);

    // On startup, try to redeem any unredeemed positions
    if !dry_run {
        startup_redeem(clob, &http).await;
    }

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

        // Wait until WATCH_SECONDS before end, then connect WS
        if remaining > WATCH_SECONDS + 2 {
            // Fetch Chainlink price early as candle open reference
            // This is close to the actual candle start (within ~5 min)
            let cl_open = fetch_btc_chainlink(&http).await;
            let wait = (remaining - WATCH_SECONDS - 1) as u64;
            tracing::info!("{} — CL open=${:.2}, waiting {}s...", market.title, cl_open, wait);
            // Store for later use
            // We re-fetch after sleep to get the most accurate reading
            tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
            continue;
        }

        tracing::info!("{} — connecting WS with {}s left...", market.title, remaining);

        // Fetch Chainlink price as candle open reference
        // At ~20s before end, Chainlink may have drifted from the actual open.
        // Ideally we'd have captured it at candle start, but this is our best proxy.
        let candle_open_cl = fetch_btc_chainlink(&http).await;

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
    // Strategy: connect websocket, watch real-time prices, trigger when
    // the best ask >= TRIGGER_PRICE within the PLACE_SECONDS window.

    // Connect websocket
    let (ws_stream, _) = tokio_tungstenite::connect_async(WS_URL).await?;
    let (mut ws_write, mut ws_read) = ws_stream.split();

    // Subscribe to both tokens
    let sub = serde_json::json!({
        "assets_ids": [market.token_up, market.token_down],
        "type": "market",
    });
    ws_write.send(WsMessage::Text(sub.to_string().into())).await?;

    let price_http = reqwest::Client::new();
    tracing::info!("  WS connected | Chainlink open ref: ${:.2}", candle_open_cl);

    // Track prices
    let mut up_price: f64 = 0.0;
    let mut down_price: f64 = 0.0;
    let mut btc_binance: f64 = 0.0;
    let mut btc_chainlink: f64 = 0.0;
    let mut ordered = false;
    let mut order_id: Option<String> = None;
    let mut order_side: Option<String> = None;
    let mut order_shares: f64 = 0.0;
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

    // Watch loop — runs until market ends or we place an order
    let timeout_secs = (market.end_ts - Utc::now().timestamp() + 3).max(1) as u64;
    let watch_result = tokio::time::timeout(
        std::time::Duration::from_secs(timeout_secs),
        async {
            while let Some(msg_result) = ws_read.next().await {
                let msg = match msg_result {
                    Ok(m) => m,
                    Err(e) => {
                        tracing::warn!("  WS recv error: {}", e);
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
                            // Extract best (lowest) ask as our price signal
                            if let Some(asks) = mkt.get("asks").and_then(|a| a.as_array()) {
                                let best_ask = asks.iter()
                                    .filter_map(|a| a.get("price")
                                        .and_then(|p| p.as_str().and_then(|s| s.parse::<f64>().ok())))
                                    .fold(f64::INFINITY, f64::min);
                                if best_ask < f64::INFINITY {
                                    if asset_id == market.token_up { up_price = best_ask; }
                                    else if asset_id == market.token_down { down_price = best_ask; }
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // Log prices every 1 second in the last 5s, every 3s otherwise
                let log_interval = if remaining <= 5 { 1 } else { 3 };
                if last_log.elapsed().as_secs() >= log_interval && (up_price > 0.01 || down_price > 0.01) {
                    // Fetch BTC prices in the last 10 seconds
                    if remaining <= 10 {
                        let (b, c) = tokio::join!(
                            fetch_btc_binance(&price_http),
                            fetch_btc_chainlink(&price_http),
                        );
                        btc_binance = b;
                        btc_chainlink = c;
                    }
                    log_prices(&market.slug, remaining, up_price, down_price, btc_binance, btc_chainlink);
                    if remaining <= 5 {
                        tracing::info!("  {}s left | UP=${:.3} DOWN=${:.3} | BIN=${:.2} CL=${:.2}",
                            remaining, up_price, down_price, btc_binance, btc_chainlink);
                    }
                    last_log = Instant::now();
                }

                // Only place order at <= PLACE_SECONDS (1s) before end
                if !ordered && remaining <= PLACE_SECONDS {
                    let buy_up = up_price >= TRIGGER_PRICE;
                    let buy_down = down_price >= TRIGGER_PRICE;

                    if !buy_up && !buy_down { continue; }

                    // Filter out one-sided spikes: if UP+DOWN is too wide,
                    // one side spiked without the other adjusting = unreliable
                    let spread_sum = up_price + down_price;
                    if spread_sum > MAX_SPREAD_SUM {
                        tracing::debug!("  SKIP spread: ${:.3}+${:.3}=${:.3} | {}s",
                            up_price, down_price, spread_sum, remaining);
                        continue;
                    }

                    let trigger_price = up_price.max(down_price);
                    tracing::info!("  TRIGGER! UP=${:.3} DOWN=${:.3} (sum=${:.3}) | {}s left | BIN=${:.2} CL=${:.2}",
                        up_price, down_price, spread_sum, remaining, btc_binance, btc_chainlink);
                    log_prices(&market.slug, remaining, up_price, down_price, btc_binance, btc_chainlink);

                    if dry_run {
                        tracing::info!("  DRY RUN — would place order");
                        log_trade(&market.slug, "BOTH", trigger_price, BUY_PRICE, 0.0, remaining, 0, "DRY_RUN");
                        ordered = true;
                        break;
                    }

                    // Check balance
                    let balance = clob.get_usdc_balance().await.unwrap_or(0.0);
                    let affordable = (balance * MAX_POSITION_FRAC / BUY_PRICE).floor().max(5.0);
                    if affordable * BUY_PRICE > balance {
                        tracing::warn!("  Balance too low: ${:.2}", balance);
                        log_trade(&market.slug, "SKIP", trigger_price, BUY_PRICE, 0.0, remaining, 0, "SKIP_LOW_BALANCE");
                        ordered = true;
                        break;
                    }

                    let (side, token) = if buy_up {
                        ("UP", &market.token_up)
                    } else {
                        ("DOWN", &market.token_down)
                    };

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
                            order_id = Some(resp.order_id.clone());
                            order_side = Some(side.to_string());
                            order_shares = affordable;
                            log_trade(&market.slug, side, trigger_price, BUY_PRICE, affordable,
                                remaining, ms, &format!("ORDER_{}", resp.status));
                            send_discord(side, trigger_price, BUY_PRICE, affordable,
                                remaining, ms, &format!("ORDER_{}", resp.status), &market.slug).await;
                        }
                        Err(e) => {
                            let ms = t0.elapsed().as_millis();
                            tracing::warn!("  {} order error: {} | {}ms", side, e, ms);
                            log_trade(&market.slug, side, trigger_price, BUY_PRICE, affordable,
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
        tracing::info!("  WS watch timed out");
    }

    // Log final state if we didn't trade
    if !ordered {
        let remaining = market.end_ts - Utc::now().timestamp();
        if up_price > 0.01 || down_price > 0.01 {
            tracing::info!("  No trigger — UP=${:.3} DOWN=${:.3}", up_price, down_price);
            log_prices(&market.slug, remaining, up_price, down_price, btc_binance, btc_chainlink);
            log_trade(&market.slug, "NONE", up_price.max(down_price), BUY_PRICE, 0.0,
                remaining, 0, "SKIP_LOW_PRICE");
        }
    }

    // Wait for market to resolve
    let remaining = market.end_ts - Utc::now().timestamp();
    if remaining > 0 {
        tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 3)).await;
    }

    // Check fills and redeem
    if let Some(oid) = &order_id {
        let side = order_side.as_deref().unwrap_or("?");

        match clob.get_order(oid).await {
            Ok(order) => {
                let matched: f64 = order.get("size_matched")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                let status = order.get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");

                if matched > 0.0 {
                    let profit = matched * (1.0 - BUY_PRICE);
                    tracing::info!("  {} FILLED! {:.1}sh matched | profit=${:.2} | status={}",
                        side, matched, profit, status);
                    log_trade(&market.slug, side, BUY_PRICE, BUY_PRICE, matched, 0, 0,
                        &format!("FILLED_{}", status));
                    send_discord(side, BUY_PRICE, BUY_PRICE, matched, 0, 0,
                        &format!("FILLED {:.0}sh profit=${:.2}", matched, profit), &market.slug).await;

                    // Auto-redeem
                    redeem_position(clob, market, side, matched).await;
                } else {
                    tracing::info!("  {} not filled | status={}", side, status);
                }
            }
            Err(e) => tracing::warn!("  Order check error: {}", e),
        }
    }

    // Log resolution after redeem settles (CTF payouts should be on-chain by now)
    log_resolution(&price_http, &market.slug, candle_open_cl, &market.condition_id).await;

    // Discord summary for this market
    let decision = if order_id.is_some() {
        let side = order_side.as_deref().unwrap_or("?");
        format!("TRADED {} {:.0}sh", side, order_shares)
    } else {
        format!("SKIPPED (UP=${:.3} DOWN=${:.3})", up_price, down_price)
    };
    send_discord(&decision, up_price.max(down_price), BUY_PRICE, order_shares,
        0, 0, &decision, &market.slug).await;

    Ok(())
}

async fn redeem_position(clob: &ClobClient, market: &Btc5mMarket, side: &str, shares: f64) {
    tracing::info!("  Redeeming {} position ({:.0} shares)...", side, shares);

    let rlr_key = match std::env::var("RELAYER_API_KEY") {
        Ok(k) => k,
        Err(_) => {
            tracing::info!("  No RELAYER_API_KEY — manual redemption needed");
            return;
        }
    };

    tokio::time::sleep(std::time::Duration::from_secs(10)).await;
    let bal_before = clob.get_usdc_balance().await.unwrap_or(0.0);

    let filled_token = if side == "UP" { &market.token_up } else { &market.token_down };
    for attempt in 1..=5 {
        match crate::simple_relayer::SimpleRelayer::new(clob.signer().clone(), &rlr_key) {
            Ok(rlr) => {
                match rlr.redeem_positions(&market.condition_id).await {
                    Ok(()) => tracing::info!("  Redeem attempt {}/5 submitted", attempt),
                    Err(e) => tracing::warn!("  Redeem attempt {}/5 error: {}", attempt, e),
                }
            }
            Err(e) => {
                tracing::warn!("  Relayer init error: {}", e);
                break;
            }
        }

        tracing::info!("  Waiting 60s for on-chain settlement...");
        tokio::time::sleep(std::time::Duration::from_secs(60)).await;

        let (token_bal, _) = clob.get_balance_allowance(filled_token).await.unwrap_or((0.0, 0.0));
        if token_bal < 0.1 {
            let bal_after = clob.get_usdc_balance().await.unwrap_or(0.0);
            let redeemed = bal_after - bal_before;
            tracing::info!("  REDEEMED! ${:.2} → ${:.2} (+${:.2})", bal_before, bal_after, redeemed);
            send_discord(side, BUY_PRICE, BUY_PRICE, shares, 0, 0,
                &format!("REDEEMED +${:.2}", redeemed), &market.slug).await;
            return;
        }
        tracing::warn!("  Still {:.1} tokens held after attempt {}/5", token_bal, attempt);
    }
}
