//! Coinbase L2 book feed for BTC-USD mid-price tracking.
//!
//! Adapted from EVPOLY's coinbase_ws.rs. Provides:
//! - Real-time L2 book state (best bid/ask/mid/spread)
//! - Period anchor prices (candle opens for 5m/15m/1h)
//! - Feed health state machine (Invalid/Warmup/Healthy)
//! - Trade notional tracking

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use tokio::time::sleep;
use tokio_tungstenite::tungstenite::Message;

const PRICE_SCALE: f64 = 10_000.0;
const WS_URL: &str = "wss://ws-feed.exchange.coinbase.com";
const PRODUCT_ID: &str = "BTC-USD";
const WARMUP_SEC: u64 = 8;
const RECONNECT_MIN_SEC: u64 = 1;
const RECONNECT_MAX_SEC: u64 = 20;
const INACTIVITY_TIMEOUT_SEC: u64 = 20;
const DEPTH_LEVELS: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedState {
    Invalid,
    Warmup,
    Healthy,
}

#[derive(Debug, Clone)]
pub struct PeriodAnchor {
    pub period_open_ts: i64,
    pub anchor_price: f64,
    pub source_trade_ts_ms: i64,
}

#[derive(Debug, Clone)]
pub struct CoinbaseState {
    pub feed_state: FeedState,
    pub best_bid: Option<f64>,
    pub best_ask: Option<f64>,
    pub mid_price: Option<f64>,
    pub spread: Option<f64>,
    pub bid_depth: f64,
    pub ask_depth: f64,
    pub imbalance: Option<f64>,
    pub last_trade_price: Option<f64>,
    pub last_trade_ts_ms: i64,
    pub last_update_ms: i64,
    /// Period anchors for 5-minute candles
    pub period_anchors_5m: Vec<PeriodAnchor>,
    /// Period anchors for 1-hour candles
    pub period_anchors_1h: Vec<PeriodAnchor>,
}

impl Default for CoinbaseState {
    fn default() -> Self {
        Self {
            feed_state: FeedState::Invalid,
            best_bid: None,
            best_ask: None,
            mid_price: None,
            spread: None,
            bid_depth: 0.0,
            ask_depth: 0.0,
            imbalance: None,
            last_trade_price: None,
            last_trade_ts_ms: 0,
            last_update_ms: 0,
            period_anchors_5m: Vec::new(),
            period_anchors_1h: Vec::new(),
        }
    }
}

pub type SharedCoinbaseState = Arc<tokio::sync::RwLock<CoinbaseState>>;

pub fn new_shared_state() -> SharedCoinbaseState {
    Arc::new(tokio::sync::RwLock::new(CoinbaseState::default()))
}

// Internal book runtime
struct BookRuntime {
    bids: BTreeMap<i64, f64>,
    asks: BTreeMap<i64, f64>,
    snapshot_received: bool,
    warmup_started_ms: Option<i64>,
    last_trade_price: Option<f64>,
    last_trade_ts_ms: Option<i64>,
    period_anchors_5m: VecDeque<PeriodAnchor>,
    period_anchors_1h: VecDeque<PeriodAnchor>,
}

impl BookRuntime {
    fn new() -> Self {
        Self {
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            snapshot_received: false,
            warmup_started_ms: None,
            last_trade_price: None,
            last_trade_ts_ms: None,
            period_anchors_5m: VecDeque::new(),
            period_anchors_1h: VecDeque::new(),
        }
    }

    fn clear(&mut self) {
        self.bids.clear();
        self.asks.clear();
        self.snapshot_received = false;
        self.warmup_started_ms = None;
        // Keep anchors across reconnects
    }

    fn apply_snapshot(&mut self, bids: &[Vec<String>], asks: &[Vec<String>]) {
        self.bids.clear();
        self.asks.clear();
        for level in bids {
            if let Some((key, size)) = parse_level(level) {
                if size > 0.0 { self.bids.insert(key, size); }
            }
        }
        for level in asks {
            if let Some((key, size)) = parse_level(level) {
                if size > 0.0 { self.asks.insert(key, size); }
            }
        }
        self.snapshot_received = true;
    }

    fn apply_update(&mut self, changes: &[Vec<String>]) {
        for change in changes {
            if change.len() < 3 { continue; }
            let side = change[0].trim().to_ascii_lowercase();
            let Some((key, size)) = parse_price_size(&change[1], &change[2]) else { continue };
            let book = if side == "buy" { &mut self.bids } else if side == "sell" { &mut self.asks } else { continue };
            if size <= 0.0 { book.remove(&key); } else { book.insert(key, size); }
        }
    }

    fn top_of_book(&self) -> Option<(f64, f64)> {
        let bid = self.bids.iter().next_back().map(|(k, _)| decode(*k))?;
        let ask = self.asks.iter().next().map(|(k, _)| decode(*k))?;
        Some((bid, ask))
    }

    fn is_crossed(&self) -> bool {
        self.top_of_book().map(|(b, a)| b >= a).unwrap_or(true)
    }

    fn depth_totals(&self) -> (f64, f64) {
        let bid: f64 = self.bids.iter().rev().take(DEPTH_LEVELS).map(|(_, s)| s).sum();
        let ask: f64 = self.asks.iter().take(DEPTH_LEVELS).map(|(_, s)| s).sum();
        (bid, ask)
    }

    fn apply_trade(&mut self, price: f64, ts_ms: i64) {
        // Check 5m period boundary crossing
        if let (Some(prev_ts), Some(prev_price)) = (self.last_trade_ts_ms, self.last_trade_price) {
            let prev_5m = prev_ts / 300_000;
            let curr_5m = ts_ms / 300_000;
            if curr_5m > prev_5m && prev_ts > 0 {
                self.period_anchors_5m.push_back(PeriodAnchor {
                    period_open_ts: curr_5m * 300,
                    anchor_price: prev_price,
                    source_trade_ts_ms: prev_ts,
                });
                while self.period_anchors_5m.len() > 32 { self.period_anchors_5m.pop_front(); }
            }

            // Check 1h period boundary crossing
            let prev_1h = prev_ts / 3_600_000;
            let curr_1h = ts_ms / 3_600_000;
            if curr_1h > prev_1h && prev_ts > 0 {
                self.period_anchors_1h.push_back(PeriodAnchor {
                    period_open_ts: curr_1h * 3600,
                    anchor_price: prev_price,
                    source_trade_ts_ms: prev_ts,
                });
                while self.period_anchors_1h.len() > 32 { self.period_anchors_1h.pop_front(); }
            }
        }

        self.last_trade_price = Some(price);
        self.last_trade_ts_ms = Some(ts_ms);
    }

    fn publish(&self, state: &mut CoinbaseState, now_ms: i64) {
        state.last_update_ms = now_ms;
        if let Some((bid, ask)) = self.top_of_book() {
            state.best_bid = Some(bid);
            state.best_ask = Some(ask);
            state.mid_price = Some((bid + ask) / 2.0);
            state.spread = Some((ask - bid).max(0.0));
        }
        let (bd, ad) = self.depth_totals();
        state.bid_depth = bd;
        state.ask_depth = ad;
        let total = bd + ad;
        state.imbalance = if total > 0.0 { Some(((bd - ad) / total).clamp(-1.0, 1.0)) } else { None };
        state.last_trade_price = self.last_trade_price;
        state.last_trade_ts_ms = self.last_trade_ts_ms.unwrap_or(0);
        state.period_anchors_5m = self.period_anchors_5m.iter().cloned().collect();
        state.period_anchors_1h = self.period_anchors_1h.iter().cloned().collect();
    }
}

fn parse_level(level: &[String]) -> Option<(i64, f64)> {
    if level.len() < 2 { return None; }
    parse_price_size(&level[0], &level[1])
}

fn parse_price_size(price_raw: &str, size_raw: &str) -> Option<(i64, f64)> {
    let price: f64 = price_raw.trim().parse().ok()?;
    let size: f64 = size_raw.trim().parse().ok()?;
    if !price.is_finite() || !size.is_finite() || price <= 0.0 { return None; }
    Some((encode(price), size.max(0.0)))
}

fn encode(price: f64) -> i64 { (price * PRICE_SCALE).round() as i64 }
fn decode(key: i64) -> f64 { key as f64 / PRICE_SCALE }

fn parse_iso8601_ms(s: &str) -> Option<i64> {
    chrono::DateTime::parse_from_rfc3339(s.trim()).ok().map(|dt| dt.timestamp_millis())
}

pub fn spawn_coinbase_feed(shared: SharedCoinbaseState) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut backoff = RECONNECT_MIN_SEC;
        let mut runtime = BookRuntime::new();

        loop {
            match tokio_tungstenite::connect_async(WS_URL).await {
                Ok((mut ws, _)) => {
                    tracing::info!("Coinbase WS connected");
                    runtime.clear();
                    backoff = RECONNECT_MIN_SEC;

                    {
                        let mut guard = shared.write().await;
                        guard.feed_state = FeedState::Invalid;
                    }

                    let sub = serde_json::json!({
                        "type": "subscribe",
                        "product_ids": [PRODUCT_ID],
                        "channels": ["level2_batch", "matches"]
                    });
                    if ws.send(Message::Text(sub.to_string().into())).await.is_err() {
                        tracing::warn!("Coinbase subscribe failed");
                        continue;
                    }

                    loop {
                        let msg = tokio::time::timeout(
                            Duration::from_secs(INACTIVITY_TIMEOUT_SEC),
                            ws.next(),
                        ).await;

                        let msg = match msg {
                            Ok(Some(Ok(Message::Text(t)))) => t,
                            Ok(Some(Ok(_))) => continue,
                            _ => {
                                tracing::warn!("Coinbase WS timeout/error, reconnecting");
                                let mut guard = shared.write().await;
                                guard.feed_state = FeedState::Invalid;
                                break;
                            }
                        };

                        let now_ms = chrono::Utc::now().timestamp_millis();

                        let v: serde_json::Value = match serde_json::from_str(msg.as_ref()) {
                            Ok(v) => v,
                            Err(_) => continue,
                        };

                        let msg_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");

                        match msg_type {
                            "snapshot" => {
                                let bids: Vec<Vec<String>> = v.get("bids")
                                    .and_then(|b| serde_json::from_value(b.clone()).ok())
                                    .unwrap_or_default();
                                let asks: Vec<Vec<String>> = v.get("asks")
                                    .and_then(|a| serde_json::from_value(a.clone()).ok())
                                    .unwrap_or_default();
                                runtime.apply_snapshot(&bids, &asks);
                                if runtime.is_crossed() {
                                    tracing::warn!("Coinbase crossed book after snapshot");
                                    let mut guard = shared.write().await;
                                    guard.feed_state = FeedState::Invalid;
                                    break;
                                }
                            }
                            "l2update" => {
                                if !runtime.snapshot_received { continue; }
                                let changes: Vec<Vec<String>> = v.get("changes")
                                    .and_then(|c| serde_json::from_value(c.clone()).ok())
                                    .unwrap_or_default();
                                runtime.apply_update(&changes);
                                if runtime.is_crossed() {
                                    tracing::warn!("Coinbase crossed book");
                                    let mut guard = shared.write().await;
                                    guard.feed_state = FeedState::Invalid;
                                    break;
                                }
                            }
                            "match" | "last_match" => {
                                let price: f64 = v.get("price")
                                    .and_then(|p| p.as_str().and_then(|s| s.parse().ok()))
                                    .unwrap_or(0.0);
                                let ts = v.get("time")
                                    .and_then(|t| t.as_str().and_then(parse_iso8601_ms))
                                    .unwrap_or(now_ms);
                                if price > 0.0 {
                                    runtime.apply_trade(price, ts);
                                }
                            }
                            "subscriptions" | "heartbeat" => {}
                            "error" => {
                                let reason = v.get("reason").and_then(|r| r.as_str()).unwrap_or("unknown");
                                tracing::warn!("Coinbase error: {}", reason);
                                let mut guard = shared.write().await;
                                guard.feed_state = FeedState::Invalid;
                                break;
                            }
                            _ => {}
                        }

                        // Publish state
                        {
                            let mut guard = shared.write().await;
                            runtime.publish(&mut guard, now_ms);

                            // State machine
                            if !runtime.snapshot_received || runtime.is_crossed() {
                                guard.feed_state = FeedState::Invalid;
                            } else if guard.feed_state == FeedState::Healthy {
                                // stay healthy
                            } else {
                                let started = runtime.warmup_started_ms.unwrap_or(now_ms);
                                runtime.warmup_started_ms = Some(started);
                                if now_ms - started >= (WARMUP_SEC as i64 * 1000) {
                                    if guard.feed_state != FeedState::Healthy {
                                        tracing::info!("Coinbase feed HEALTHY (mid=${:.2})",
                                            guard.mid_price.unwrap_or(0.0));
                                    }
                                    guard.feed_state = FeedState::Healthy;
                                } else {
                                    guard.feed_state = FeedState::Warmup;
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!("Coinbase connect failed: {}", e);
                }
            }

            sleep(Duration::from_secs(backoff)).await;
            backoff = (backoff * 2).min(RECONNECT_MAX_SEC);
        }
    })
}
