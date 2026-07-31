//! BTC 5-minute Adaptive Position Builder.
//!
//! P1: Post-only GTC bid at $0.48 on prev candle direction at candle open (30% budget)
//! P2: FAK at best ask (≤$0.60) when lead ≥ 0.05% AND P1 didn't fill (40% budget)
//! P3: Resting GTC bid at $0.49 on OTHER side if direction flips (10% budget hedge)
//!
//! Uses Coinbase L2 mid-price for direction signal.

use anyhow::Result;
use chrono::Utc;
use std::time::Instant;

use crate::clob::{ClobClient, OrderSide, OrderType};
use crate::coinbase_feed::{FeedState, SharedCoinbaseState};

const GAMMA_BASE: &str = "https://gamma-api.polymarket.com";
const LOG_FILE: &str = "/opt/polymarket-weather/adaptive_trades.csv";

// P1: Early entry
const P1_BID_PRICE: f64 = 0.49;     // Post-only GTC at $0.49 — rests only, never sweeps
const P1_FRAC: f64 = 0.30;          // 30% of budget
const P1_WAIT_SECS: i64 = 5;        // Wait 5s for CLOB to be ready (avoids "425 Too Early")

// P2/P3: Removed — rethinking

const MIN_BALANCE: f64 = 2.0;
const POLL_INTERVAL: u64 = 3;       // Check every 3 seconds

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
        .get(&url).timeout(std::time::Duration::from_secs(5))
        .send().await?.json().await?;
    if resp.is_empty() { return Ok(None); }
    let event = &resp[0];
    let title = event.get("title").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let mv = match event.get("markets") { Some(v) => v, None => return Ok(None) };
    let markets: Vec<serde_json::Value> = if mv.is_string() {
        serde_json::from_str(mv.as_str().unwrap())?
    } else { serde_json::from_value(mv.clone())? };
    if markets.is_empty() { return Ok(None); }
    let m = &markets[0];
    let condition_id = m.get("conditionId").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let tokens_str = m.get("clobTokenIds").and_then(|v| v.as_str()).unwrap_or("[]");
    let tokens: Vec<String> = serde_json::from_str(tokens_str).unwrap_or_default();
    let end_str = m.get("endDate").and_then(|v| v.as_str()).unwrap_or("");
    let end_ts = chrono::DateTime::parse_from_rfc3339(end_str).map(|dt| dt.timestamp()).unwrap_or(0);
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

async fn send_discord(result: &str, slug: &str, pnl: f64, balance: f64,
                      up_shares: f64, down_shares: f64, phases: &str) {
    let url = match std::env::var("DISCORD_WEBHOOK_ADAPTIVE")
        .or_else(|_| std::env::var("DISCORD_WEBHOOK_PENNY")) {
        Ok(u) => u, Err(_) => return,
    };
    let color = if pnl > 0.0 { 0x2ecc71 } else if pnl < 0.0 { 0xe74c3c } else { 0x3498db };
    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("Adaptive | {} | ${:+.2}", result, pnl),
            "fields": [
                {"name": "Market", "value": slug, "inline": false},
                {"name": "Position", "value": format!("UP {:.1} + DOWN {:.1}", up_shares, down_shares), "inline": true},
                {"name": "Phases", "value": phases, "inline": true},
                {"name": "Balance", "value": format!("${:.2}", balance), "inline": true},
            ],
            "color": color,
            "footer": {"text": "adaptive-5m"},
            "timestamp": Utc::now().to_rfc3339(),
        }]
    });
    let _ = reqwest::Client::new().post(&url).json(&payload)
        .timeout(std::time::Duration::from_secs(3)).send().await;
}

fn log_trade(slug: &str, phase: &str, direction: &str, price: f64, shares: f64,
             lead_pct: f64, secs_in: i64, status: &str) {
    let exists = std::path::Path::new(LOG_FILE).exists();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(LOG_FILE) {
        use std::io::Write;
        if !exists {
            let _ = writeln!(f, "timestamp,slug,phase,direction,price,shares,lead_pct,secs_in,status");
        }
        let _ = writeln!(f, "{},{},{},{},{:.3},{:.1},{:.4},{},{}", Utc::now().to_rfc3339(),
            slug, phase, direction, price, shares, lead_pct, secs_in, status);
    }
}

pub async fn run_adaptive_bot(clob: &ClobClient, coinbase: SharedCoinbaseState, dry_run: bool) {
    let http = reqwest::Client::new();

    let trade_size: f64 = std::env::var("ADAPTIVE_TRADE_SIZE")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(5.0);

    tracing::info!("=== BTC 5-Min Adaptive Position Builder ===");
    tracing::info!("  P1: POST_ONLY ${:.2} ({:.0}%) + TP sell @$0.95 | prev candle direction",
        P1_BID_PRICE, P1_FRAC*100.0);
    tracing::info!("  TradeSize=${:.0}, dry_run={}", trade_size, dry_run);

    let bal = clob.get_usdc_balance().await.unwrap_or(0.0);
    tracing::info!("  USDC balance: ${:.2}", bal);

    loop {
        let market = match get_current_market(&http).await {
            Ok(Some(m)) => m,
            Ok(None) => { tokio::time::sleep(std::time::Duration::from_secs(5)).await; continue; }
            Err(e) => { tracing::warn!("Market fetch: {e}"); tokio::time::sleep(std::time::Duration::from_secs(10)).await; continue; }
        };

        let now = Utc::now().timestamp();
        let candle_open_ts = market.end_ts - 300;
        let secs_in = now - candle_open_ts;

        // Wait for next candle if too far in
        if secs_in > 15 {
            let next_open = market.end_ts;
            let wait = (next_open - now).max(1) as u64;
            tracing::info!("{} — {}s in, waiting {}s...", market.title, secs_in, wait);
            tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
            continue;
        }

        // Get candle open
        let cb_open = {
            let g = coinbase.read().await;
            g.period_anchors_5m.iter().rev()
                .find(|a| a.period_open_ts == candle_open_ts)
                .map(|a| a.anchor_price)
                .or(g.mid_price)
                .unwrap_or(0.0)
        };
        if cb_open < 1000.0 {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            continue;
        }

        tracing::info!("{} — CB open=${:.2}", market.title, cb_open);

        match run_candle(&market, clob, &coinbase, &http, dry_run, cb_open, trade_size).await {
            Ok(_) => {}
            Err(e) => tracing::warn!("Candle error: {e}"),
        }

        let remaining = market.end_ts - Utc::now().timestamp();
        if remaining > 0 {
            tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 5)).await;
        } else {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        }
    }
}

async fn run_candle(
    market: &Btc5mMarket,
    clob: &ClobClient,
    coinbase: &SharedCoinbaseState,
    http: &reqwest::Client,
    dry_run: bool,
    cb_open: f64,
    trade_size: f64,
) -> Result<()> {
    let candle_open_ts = market.end_ts - 300;

    let balance = clob.get_usdc_balance().await.unwrap_or(0.0);
    if balance < MIN_BALANCE {
        tracing::warn!("  Balance too low: ${:.2}", balance);
        return Ok(());
    }
    let budget = trade_size.min(balance - 0.50);

    // State tracking
    let mut p1_order_id: Option<String> = None;
    let mut p1_direction: Option<String> = None;
    let mut p1_filled = false;
    let mut tp_placed = false;

    // Wait for P1 timing
    loop {
        let secs_in = Utc::now().timestamp() - candle_open_ts;
        if secs_in >= P1_WAIT_SECS { break; }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }

    // === P1: Place resting bid using PREVIOUS candle direction (trend following) ===
    // Use Coinbase period anchors — no API call needed, instant
    let prev_candle_open_ts = candle_open_ts - 300;
    let (prev_open, cb_mid, healthy) = {
        let g = coinbase.read().await;
        let prev = g.period_anchors_5m.iter().rev()
            .find(|a| a.period_open_ts == prev_candle_open_ts)
            .map(|a| a.anchor_price)
            .unwrap_or(0.0);
        (prev, g.mid_price.unwrap_or(0.0), g.feed_state == FeedState::Healthy)
    };
    if healthy && cb_mid > 1000.0 {
        // Previous candle: open = prev_open, close ≈ cb_open (current candle's open)
        let direction = if prev_open > 1000.0 {
            if cb_open >= prev_open { "UP" } else { "DOWN" }
        } else {
            // No Coinbase anchor — fallback to Gamma API for previous market resolution
            let prev_slug = format!("btc-updown-5m-{}", candle_open_ts - 300);
            let gamma_dir = {
                let url = format!("{}/events?slug={}", GAMMA_BASE, prev_slug);
                match http.get(&url).timeout(std::time::Duration::from_secs(3)).send().await {
                    Ok(r) => {
                        if let Ok(data) = r.json::<Vec<serde_json::Value>>().await {
                            data.first()
                                .and_then(|e| e.get("markets"))
                                .and_then(|mv| {
                                    let markets: Vec<serde_json::Value> = if mv.is_string() {
                                        serde_json::from_str(mv.as_str().unwrap_or("[]")).ok()?
                                    } else { serde_json::from_value(mv.clone()).ok()? };
                                    let m = markets.first()?;
                                    let prices: Vec<String> = serde_json::from_str(
                                        m.get("outcomePrices")?.as_str()?).ok()?;
                                    let up: f64 = prices.first()?.parse().ok()?;
                                    let down: f64 = prices.get(1)?.parse().ok()?;
                                    if up > 0.9 { Some("UP") }
                                    else if down > 0.9 { Some("DOWN") }
                                    else { None }
                                })
                        } else { None }
                    }
                    Err(_) => None,
                }
            };
            match gamma_dir {
                Some(dir) => {
                    tracing::info!("  P1 using Gamma API fallback — prev={}", dir);
                    dir
                }
                None => {
                    tracing::info!("  P1 skip — no anchor and Gamma API not resolved yet");
                    return Ok(());
                }
            }
        };
        let prev_move = (cb_open - prev_open).abs();
        let lead_pct = (prev_move / prev_open) * 100.0;
        let token = if direction == "UP" { &market.token_up } else { &market.token_down };
        let shares = (budget * P1_FRAC / P1_BID_PRICE).floor().max(5.0);
        let secs_in = Utc::now().timestamp() - candle_open_ts;

        tracing::info!("  P1 {}s | {} (prev candle) lead={:.3}% | POST_ONLY {:.0}@${:.2}",
            secs_in, direction, lead_pct, shares, P1_BID_PRICE);

        if !dry_run {
            match clob.place_order_opts(token, P1_BID_PRICE, shares,
                OrderSide::Buy, OrderType::Gtc, false, market.fee_rate, true).await {
                Ok(resp) => {
                    tracing::info!("  P1 {} status={} | {}", direction, resp.status, resp.order_id);
                    if resp.status == "matched" {
                        // POST_ONLY should never match immediately — if it does, treat as error
                        tracing::warn!("  P1 POST_ONLY matched immediately — unexpected, skipping");
                        log_trade(&market.slug, "P1", direction, P1_BID_PRICE, shares, lead_pct, secs_in, "POST_ONLY_SWEPT");
                    } else {
                        p1_order_id = Some(resp.order_id.clone());
                        p1_direction = Some(direction.to_string());
                        log_trade(&market.slug, "P1", direction, P1_BID_PRICE, shares, lead_pct, secs_in,
                            &format!("POST_ONLY_{}", resp.status));
                    }
                }
                Err(e) => {
                    let err_str = format!("{}", e);
                    if err_str.contains("crosses book") {
                        tracing::info!("  P1 POST_ONLY rejected — asks ≤${:.2}, skipping (adverse selection filter)", P1_BID_PRICE);
                        log_trade(&market.slug, "P1", direction, P1_BID_PRICE, shares, lead_pct, secs_in, "POST_ONLY_REJECTED");
                    } else {
                        tracing::warn!("  P1 error: {}", e);
                        log_trade(&market.slug, "P1", direction, P1_BID_PRICE, shares, lead_pct, secs_in, "ERROR");
                    }
                }
            }
        } else {
            p1_direction = Some(direction.to_string());
            tracing::info!("  P1 DRY {} {:.0}@${:.2}", direction, shares, P1_BID_PRICE);
            log_trade(&market.slug, "P1", direction, P1_BID_PRICE, shares, lead_pct, secs_in, "DRY_POST_ONLY");
        }
    }

    // === Monitor loop: check P1 fill, trigger P2/P3 ===
    loop {
        let now = Utc::now().timestamp();
        let secs_in = now - candle_open_ts;
        let remaining = market.end_ts - now;

        if remaining <= 10 { break; }

        // Read Coinbase
        let (cb_mid, healthy) = {
            let g = coinbase.read().await;
            (g.mid_price.unwrap_or(0.0), g.feed_state == FeedState::Healthy)
        };
        if !healthy || cb_mid < 1000.0 {
            tokio::time::sleep(std::time::Duration::from_secs(POLL_INTERVAL)).await;
            continue;
        }

        let diff = cb_mid - cb_open;
        let lead_pct = (diff.abs() / cb_open) * 100.0;
        let current_direction = if diff >= 0.0 { "UP" } else { "DOWN" };

        // Check if P1 GTC filled
        if !p1_filled && !dry_run {
            if let Some(ref dir) = p1_direction {
                let token = if dir == "UP" { &market.token_up } else { &market.token_down };
                let (bal, _) = clob.get_balance_allowance(token).await.unwrap_or((0.0, 0.0));
                if bal > 0.1 {
                    p1_filled = true;
                    tracing::info!("  P1 FILLED! {:.1} {} tokens at {}s", bal, dir, secs_in);
                    log_trade(&market.slug, "P1_FILL", dir, P1_BID_PRICE, bal, lead_pct, secs_in, "FILLED");

                    // Place TP sell at $0.95
                    if !tp_placed {
                        let tp_price = 0.95_f64;
                        match clob.place_order(token, tp_price, bal,
                            OrderSide::Sell, OrderType::Gtc, false, market.fee_rate).await {
                            Ok(tp) => {
                                tracing::info!("  TP SELL {:.1}@${:.2} status={}", bal, tp_price, tp.status);
                                tp_placed = true;
                            }
                            Err(e) => tracing::warn!("  TP sell error: {} — will retry", e),
                        }
                    }
                }
            }
        }

        // P2/P3 removed — rethinking. Just monitor P1 fill + TP.

        tokio::time::sleep(std::time::Duration::from_secs(POLL_INTERVAL)).await;
    }

    // Cancel unfilled GTC orders before resolution
    if let Some(ref oid) = p1_order_id {
        if !p1_filled {
            let _ = clob.cancel_order(oid).await;
            tracing::info!("  Cancelled unfilled P1");
        }
    }

    // Wait for resolution
    let remaining = market.end_ts - Utc::now().timestamp();
    if remaining > 0 {
        tokio::time::sleep(std::time::Duration::from_secs(remaining as u64 + 5)).await;
    }

    // Check what we hold — quick check, don't block
    let (up_bal, _) = clob.get_balance_allowance(&market.token_up).await.unwrap_or((0.0, 0.0));
    let (down_bal, _) = clob.get_balance_allowance(&market.token_down).await.unwrap_or((0.0, 0.0));

    if up_bal < 0.1 && down_bal < 0.1 {
        tracing::info!("  No position this candle");
        return Ok(());
    }

    tracing::info!("  Position: UP {:.1} + DOWN {:.1} tokens — spawning background redeem", up_bal, down_bal);

    if dry_run {
        let (cb_close, _) = { let g = coinbase.read().await; (g.mid_price.unwrap_or(0.0), true) };
        let winner = if cb_close >= cb_open { "UP" } else { "DOWN" };
        tracing::info!("  DRY RESULT: {} won", winner);
        return Ok(());
    }

    // Spawn redemption in background — don't block next candle
    let condition_id = market.condition_id.clone();
    let slug = market.slug.clone();
    let signer = clob.signer().clone();
    let rlr_key = std::env::var("RELAYER_API_KEY").unwrap_or_default();

    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;

        for attempt in 1..=3 {
            match crate::simple_relayer::SimpleRelayer::new(signer.clone(), &rlr_key) {
                Ok(rlr) => {
                    match rlr.redeem_positions(&condition_id).await {
                        Ok(()) => tracing::info!("  [bg] Redeem {}/3 submitted for {}", attempt, &slug[slug.len()-15..]),
                        Err(e) => tracing::warn!("  [bg] Redeem {}/3 error: {}", attempt, e),
                    }
                }
                Err(_) => break,
            }
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        }
    });

    Ok(())
}
