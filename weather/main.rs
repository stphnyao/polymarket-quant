mod approval;
mod city;
mod clob;
mod config;
mod discord;
mod discovery;
mod risk;
mod simple_relayer;
mod weather_client;
mod weather_signal;

use alloy::signers::local::PrivateKeySigner;
use clap::Parser;
use clob::{ClobClient, OrderSide, OrderType};
use config::Config;
use risk::{OpenPosition, RiskState};
use std::sync::Arc;
use std::time::Duration;
use weather_client::WeatherClient;

/// Sell tokens with up to 2 retries at 60s and 120s.
/// Cancels previous order, checks balance, and refreshes bid price on each retry.
async fn sell_with_retry(
    clob: &ClobClient,
    token_id: &str,
    shares: f64,
    neg_risk: bool,
    label: &str,
) -> Option<(f64, String)> {
    let mut last_order_id = String::new();

    for attempt in 0..3 {
        if attempt > 0 {
            let wait = if attempt == 1 { 60 } else { 120 };
            tracing::info!("  {} retry #{} in {}s...", label, attempt, wait);
            tokio::time::sleep(Duration::from_secs(wait)).await;

            // Cancel previous order if any
            if !last_order_id.is_empty() {
                let _ = clob.cancel_order(&last_order_id).await;
                last_order_id.clear();
            }

            // Check if we still hold the tokens (previous order may have filled while waiting)
            match clob.get_balance_allowance(token_id).await {
                Ok((balance, _)) => {
                    if balance < 0.5 {
                        tracing::info!("  {} already sold (balance={:.1}) — no retry needed", label, balance);
                        // Return a nominal price — we don't know exact fill but it happened
                        return Some((0.0, String::new()));
                    }
                }
                Err(_) => {} // Can't check, proceed with retry
            }
        }

        // Get fresh bid
        let bid = match clob.get_best_bid(token_id).await {
            Ok(Some(b)) if b > 0.001 => b,
            _ => {
                tracing::info!("  {} no bid (attempt {})", label, attempt + 1);
                continue;
            }
        };

        tracing::info!("  SELL {} @ ${:.3} × {:.1} shares (attempt {})", label, bid, shares, attempt + 1);

        match clob.place_order(token_id, bid, shares, OrderSide::Sell, OrderType::Gtc, neg_risk, 0).await {
            Ok(resp) if resp.status == "matched" || resp.status == "live" => {
                tracing::info!("  SOLD {} @ ${:.3}", label, bid);
                return Some((bid, resp.order_id));
            }
            Ok(resp) => {
                tracing::warn!("  {} sell not filled (status={}, attempt {})", label, resp.status, attempt + 1);
                last_order_id = resp.order_id;
            }
            Err(e) => {
                tracing::warn!("  {} sell failed (attempt {}): {e}", label, attempt + 1);
            }
        }
    }

    // Final cancel of any lingering order
    if !last_order_id.is_empty() {
        let _ = clob.cancel_order(&last_order_id).await;
    }

    tracing::warn!("  {} sell failed after 3 attempts — keeping as dead weight", label);
    None
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .with_timer(tracing_subscriber::fmt::time::ChronoLocal::new(
            "%H:%M:%S%.3f".to_string(),
        ))
        .init();

    let config = Config::parse();

    tracing::info!("=================================================================");
    tracing::info!(
        "POLYMARKET WEATHER — Forecast Arbitrage [{}]",
        if config.is_dry_run() { "DRY RUN" } else { "LIVE" }
    );
    tracing::info!("  Capital:       ${:.0}", config.initial_capital);
    tracing::info!("  Min edge:      {:.0}%", config.min_edge * 100.0);
    tracing::info!("  Max trade:     ${:.0}", config.max_trade_usd);
    tracing::info!("  Kelly:         {:.0}%", config.kelly_fraction * 100.0);
    tracing::info!("  Scan interval: {}m", config.scan_interval_minutes);
    tracing::info!("  Lookahead:     {} days", config.lookahead_days);
    tracing::info!("  Cities:        {}", city::CITIES.len());
    tracing::info!("=================================================================");

    // Load credentials
    let private_key = std::env::var("POLYMARKET_PRIVATE_KEY").unwrap_or_else(|_| {
        if config.is_dry_run() {
            "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80".to_string()
        } else {
            panic!("POLYMARKET_PRIVATE_KEY must be set for live trading");
        }
    });
    let api_key = std::env::var("POLYMARKET_API_KEY").unwrap_or_default();
    let api_secret =
        std::env::var("POLYMARKET_API_SECRET").unwrap_or_else(|_| "c2VjcmV0".to_string());
    let passphrase = std::env::var("POLYMARKET_PASSPHRASE").unwrap_or_default();
    let funder_str = std::env::var("POLYMARKET_FUNDER").unwrap_or_default();

    let signer: PrivateKeySigner = private_key.parse().expect("Invalid private key");
    let funder: alloy::primitives::Address = if funder_str.is_empty() {
        signer.address()
    } else {
        funder_str.parse().expect("Invalid POLYMARKET_FUNDER")
    };

    tracing::info!("Signer: {:?}", signer.address());
    tracing::info!("Funder: {:?}", funder);

    let clob = Arc::new(ClobClient::new(
        &api_key,
        &api_secret,
        &passphrase,
        signer.clone(),
        funder,
        config.is_dry_run(),
    ));

    // Warm approval (live mode only)
    if config.live {
        tracing::info!("Warming CTF approval...");
        match approval::warm_approval(&signer, None).await {
            Ok(()) => {
                tracing::info!("Approval done, waiting 15s for indexer...");
                tokio::time::sleep(Duration::from_secs(15)).await;
            }
            Err(e) => {
                tracing::warn!("Approval warming skipped: {e}");
            }
        }
    }

    // Init relayer for gasless redeem (optional — needs RELAYER_API_KEY env var)
    let simple_rlr: Option<Arc<simple_relayer::SimpleRelayer>> = if config.live {
        match std::env::var("RELAYER_API_KEY") {
            Ok(api_key) => {
                match simple_relayer::SimpleRelayer::new(signer.clone(), &api_key) {
                    Ok(client) => {
                        tracing::info!("RELAYER: Initialized for auto-redeem");
                        Some(Arc::new(client))
                    }
                    Err(e) => {
                        tracing::warn!("RELAYER: Init failed: {e}");
                        None
                    }
                }
            }
            Err(_) => {
                tracing::info!("RELAYER: No RELAYER_API_KEY set (redeem will need manual trigger)");
                None
            }
        }
    } else {
        None
    };

    let discord_webhook = std::env::var("DISCORD_WEBHOOK_URL").ok();
    if discord_webhook.is_some() {
        tracing::info!("Discord notifications: ENABLED");
    }

    let http = reqwest::Client::new();
    let mut weather = WeatherClient::new(600); // 10min cache — check for new model runs frequently
    let mut risk_state = RiskState::new(config.initial_capital);
    // Track previous forecast means to detect changes
    let mut prev_forecasts: std::collections::HashMap<String, f64> = std::collections::HashMap::new();

    // Load persisted state from previous run
    risk_state.load_positions();
    risk_state.load_resolved();

    // Seed Paris resolved payout (17°C won, already redeemed before tracking was added)
    if !risk_state.resolved_payouts.contains_key("highest-temperature-in-paris-on-march-17-2026")
        && risk_state.positions.values().any(|p| p.event_slug == "highest-temperature-in-paris-on-march-17-2026")
    {
        risk_state.record_payout(
            "highest-temperature-in-paris-on-march-17-2026",
            10.0,  // 10 shares × $1
            2.80,  // estimated cost of 17°C position
            "17°C",
        );
        tracing::info!("Seeded Paris resolved payout: $10 payout, $2.80 cost for 17°C winner");
    }

    // Verify positions against on-chain balances
    if !risk_state.positions.is_empty() {
        tracing::info!("Verifying {} positions against on-chain balances...", risk_state.positions.len());
        let market_ids: Vec<String> = risk_state.positions.keys().cloned().collect();
        for market_id in &market_ids {
            if let Some(pos) = risk_state.positions.get_mut(market_id) {
                match clob.get_balance_allowance(&pos.token_id).await {
                    Ok((balance, _)) => {
                        if (balance - pos.shares).abs() > 0.1 {
                            tracing::warn!(
                                "  {} {}: positions.json={:.1} on-chain={:.1} — UPDATING",
                                pos.city, pos.temp_range.0, pos.shares, balance,
                            );
                            pos.cost_usd = pos.entry_price * balance;
                            pos.shares = balance;
                        } else {
                            tracing::info!("  {} {}: {:.1} shares confirmed", pos.city, pos.temp_range.0, balance);
                        }
                    }
                    Err(e) => {
                        tracing::warn!("  {} {}: balance check failed: {e}", pos.city, pos.temp_range.0);
                    }
                }
            }
        }
        // Remove positions with 0 balance
        risk_state.positions.retain(|_, p| p.shares >= 0.5);
        risk_state.save_positions();
    }

    // Sync capital with actual USDC balance
    match clob.get_usdc_balance().await {
        Ok(balance) => {
            tracing::info!("USDC balance: ${:.2}", balance);
            risk_state.current_capital = balance;
            risk_state.initial_capital = balance;
            risk_state.peak_capital = balance;
        }
        Err(e) => {
            tracing::warn!("Could not fetch USDC balance: {e}");
            // Don't Discord here — happens at startup before we have positions
        }
    }

    let scan_secs = config.scan_interval_minutes * 60;
    let mut scan_timer = tokio::time::interval(Duration::from_secs(scan_secs));
    let mut status_timer = tokio::time::interval(Duration::from_secs(60));
    let mut redeem_timer = tokio::time::interval(Duration::from_secs(3600)); // Check hourly
    let mut discord_heartbeat = tokio::time::interval(Duration::from_secs(1800)); // Discord update every 30min
    let mut last_rebalance_time: std::collections::HashMap<String, std::time::Instant> = std::collections::HashMap::new();

    tracing::info!("Event loop started. Ctrl+C to stop.");

    loop {
        tokio::select! {
            // ── Main scan: discover → forecast → find best cluster → trade ──
            _ = scan_timer.tick() => {
                // Refresh actual USDC balance
                let usdc_balance = match clob.get_usdc_balance().await {
                    Ok(b) => {
                        risk_state.current_capital = b + risk_state.positions.values().map(|p| p.cost_usd).sum::<f64>();
                        b
                    }
                    Err(_) => 0.0,
                };
                let deployed: f64 = risk_state.positions.values().map(|p| p.cost_usd).sum();
                tracing::info!("--- SCAN START (USDC: ${:.2}, deployed: ${:.2}) ---", usdc_balance, deployed);

                // Reserve $3 per active cluster for rebalancing (buying new legs when forecast shifts)
                let active_clusters: std::collections::HashSet<String> = risk_state.positions.values()
                    .map(|p| p.event_slug.clone())
                    .collect();
                let rebalance_reserve = active_clusters.len() as f64 * 3.0;
                let available_for_new = (usdc_balance - rebalance_reserve).max(0.0);

                if available_for_new < 1.0 {
                    tracing::info!("Budget exhausted (${:.2} USDC, ${:.2} reserved for rebalance, ${:.2} deployed) — skipping new trades",
                        usdc_balance, rebalance_reserve, deployed);
                    tracing::info!("--- SCAN COMPLETE | {} ---", risk_state.summary());
                    continue;
                }

                // Track which event slugs we already hold to avoid duplicates
                let held_events: std::collections::HashSet<String> = risk_state.positions.values()
                    .map(|p| p.event_slug.clone())
                    .collect();
                if !held_events.is_empty() {
                    tracing::info!("Holding {} clusters, ${:.2} available for new", held_events.len(), available_for_new);
                }

                let events = discovery::discover_events(&http, config.lookahead_days).await;
                if events.is_empty() {
                    tracing::warn!("No weather events found");
                    continue;
                }

                // Fetch forecasts for all cities (with per-city model selection)
                let mut city_forecasts = Vec::new();
                for event in &events {
                    let forecasts = match weather.get_daily_high_forecasts(event.city, 3).await {
                        Ok(f) => f,
                        Err(e) => {
                            tracing::debug!("Forecast error for {}: {e}", event.city.display_name);
                            continue;
                        }
                    };
                    let model_name = match event.city.model {
                        city::ForecastModel::Gfs => "GFS",
                        city::ForecastModel::Ecmwf => "ECMWF",
                    };
                    for f in forecasts {
                        tracing::info!(
                            "{} {} high: {:.1} (std={:.1}, {}m, {})",
                            event.city.display_name, f.target_date,
                            f.mean, f.std_dev, f.member_daily_highs.len(), model_name,
                        );
                        city_forecasts.push((event.city.slug_name.to_string(), f));
                    }
                }

                // Fetch NBM deterministic forecasts for US cities
                let mut nbm_forecasts: Vec<(String, weather_client::DeterministicForecast)> = Vec::new();
                let mut nbm_cities_fetched = std::collections::HashSet::new();
                for event in &events {
                    if event.city.model == city::ForecastModel::Gfs && !nbm_cities_fetched.contains(event.city.slug_name) {
                        nbm_cities_fetched.insert(event.city.slug_name.to_string());
                        match weather.get_nbm_forecast(event.city, 3).await {
                            Ok(forecasts) => {
                                for f in &forecasts {
                                    tracing::info!(
                                        "{} {} NBM high: {:.1}",
                                        event.city.display_name, f.target_date, f.high,
                                    );
                                }
                                for f in forecasts {
                                    nbm_forecasts.push((event.city.slug_name.to_string(), f));
                                }
                            }
                            Err(e) => {
                                tracing::debug!("NBM fetch failed for {}: {e}", event.city.display_name);
                            }
                        }
                    }
                }
                if !nbm_forecasts.is_empty() {
                    tracing::info!("Fetched {} NBM forecasts for {} US cities", nbm_forecasts.len(), nbm_cities_fetched.len());
                }

                // Fetch CLOB order books for all YES tokens across all events
                tracing::info!("Fetching order books...");
                let mut books: std::collections::HashMap<String, weather_signal::BookData> = std::collections::HashMap::new();
                for event in &events {
                    for market in &event.markets {
                        if market.token_id_yes.is_empty() || market.yes_price < 0.005 || market.yes_price > 0.995 {
                            continue;
                        }
                        match clob.get_ask_book(&market.token_id_yes).await {
                            Ok(Some((ask, depth))) => {
                                books.insert(market.token_id_yes.clone(), weather_signal::BookData {
                                    token_id: market.token_id_yes.clone(),
                                    best_ask: ask,
                                    ask_depth: depth,
                                });
                            }
                            _ => {}
                        }
                        // Rate limit — don't hammer CLOB
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                }
                tracing::info!("Fetched {} order books", books.len());

                // Find all cluster signals using real ask prices
                let cluster_signals = weather_signal::find_cluster_signals(&config, &events, &city_forecasts, &books, &nbm_forecasts);

                let tradeable: Vec<_> = cluster_signals.iter()
                    .filter(|s| s.is_tradeable(config.min_edge))
                    .collect();

                tracing::info!(
                    "Clusters: {} total, {} tradeable (edge >= {:.0}%)",
                    cluster_signals.len(), tradeable.len(), config.min_edge * 100.0,
                );

                // Log top 5 for visibility
                for (i, sig) in tradeable.iter().take(5).enumerate() {
                    let buckets_str: Vec<String> = sig.buckets.iter()
                        .map(|b| format!("{}@${:.3}(ask) {:.0}dep", b.market.bucket_label, b.ask_price, b.ask_depth))
                        .collect();
                    tracing::info!(
                        "  #{}: {} {} | edge={:.1}% | prob={:.0}% | cost=${:.3} | buckets=[{}]",
                        i + 1, sig.city_display, sig.event_slug,
                        sig.edge * 100.0, sig.cluster_prob * 100.0, sig.combined_cost,
                        buckets_str.join(", "),
                    );
                }

                // Find the best affordable cluster we don't already hold
                let mut best = None;
                let mut shares_each = 0.0f64;
                let mut total_cost = 0.0f64;

                for sig in &tradeable {
                    // Skip events we already hold
                    if held_events.contains(&sig.event_slug) {
                        continue;
                    }

                    // Each order must be >= $1.00 (CLOB minimum)
                    let min_price = sig.buckets.iter()
                        .map(|b| b.ask_price)
                        .fold(f64::INFINITY, f64::min);
                    let min_shares = ((1.0 / min_price).ceil() + 2.0).max(5.0);
                    let cost = sig.total_cost(min_shares);

                    if cost <= available_for_new {
                        tracing::info!(
                            "Selected: {} | {:.0} shares each (cheapest ${:.3}) | total ${:.2}",
                            sig.city_display, min_shares, min_price, cost,
                        );
                        best = Some(*sig);
                        shares_each = min_shares;
                        total_cost = cost;
                        break;
                    }
                }

                let best = match best {
                    Some(s) => s,
                    None => {
                        tracing::info!("No affordable new clusters (available: ${:.2})", available_for_new);
                        tracing::info!("--- SCAN COMPLETE | {} ---", risk_state.summary());
                        continue;
                    }
                };

                tracing::info!(
                    "EXECUTING CLUSTER: {} {} | {:.0}% prob | ${:.2} cost | edge={:.1}%",
                    best.city_display, best.event_slug,
                    best.cluster_prob * 100.0, total_cost, best.edge * 100.0,
                );

                // ── Phase 1: Buy all 3 buckets ──
                // Track (token_id, bucket_label, order_id, requested_shares, neg_risk, buy_price)
                let mut buy_results: Vec<(String, String, String, f64, bool, f64, crate::discovery::WeatherSubMarket)> = Vec::new();

                for bucket in &best.buckets {
                    let token_id = &bucket.market.token_id_yes;
                    if token_id.is_empty() {
                        continue;
                    }

                    let buy_price = bucket.ask_price + 0.002;

                    tracing::info!(
                        "  BUY YES {} @ ${:.3} (ask+2tick) × {:.0} shares = ${:.2}",
                        bucket.market.bucket_label, buy_price,
                        shares_each, buy_price * shares_each,
                    );

                    match clob.place_order(
                        token_id, buy_price, shares_each,
                        OrderSide::Buy, OrderType::Gtc,
                        bucket.market.neg_risk, bucket.market.fee_rate_bps,
                    ).await {
                        Ok(resp) if resp.status == "matched" || resp.status == "live" => {
                            tracing::info!("  FILLED: {} | order={}", bucket.market.bucket_label,
                                &resp.order_id[..16.min(resp.order_id.len())]);
                            buy_results.push((
                                token_id.to_string(),
                                bucket.market.bucket_label.clone(),
                                resp.order_id,
                                shares_each,
                                bucket.market.neg_risk,
                                buy_price,
                                bucket.market.clone(),
                            ));
                        }
                        Ok(resp) => {
                            tracing::warn!("  NOT FILLED: {} (status={})", bucket.market.bucket_label, resp.status);
                        }
                        Err(e) => {
                            tracing::error!("  ORDER FAILED: {} — {e}", bucket.market.bucket_label);
                            if let Some(ref url) = discord_webhook {
                                discord::send_error(url, "CLUSTER BUY", &e.to_string(),
                                    &format!("{} {}", best.city_display, bucket.market.bucket_label)).await;
                            }
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }

                // Cancel any remaining open GTC orders that didn't fully fill
                for (_, label, order_id, _, _, _, _) in &buy_results {
                    if let Err(e) = clob.cancel_order(order_id).await {
                        tracing::debug!("Cancel order {} ({}): {e}", &order_id[..16.min(order_id.len())], label);
                    }
                }
                // Wait for on-chain settlement before checking balances
                tracing::info!("Waiting 60s for on-chain settlement...");
                tokio::time::sleep(Duration::from_secs(60)).await;

                // ── Phase 2: Verify actual balances ──
                tracing::info!("Verifying fills...");
                let mut actual_shares: Vec<(String, String, f64, bool, f64, crate::discovery::WeatherSubMarket)> = Vec::new();

                for (token_id, label, _, _, neg_risk, buy_price, market) in &buy_results {
                    // Trigger balance update first
                    let _ = clob.update_balance_allowance(token_id).await;
                    tokio::time::sleep(Duration::from_millis(500)).await;

                    match clob.get_balance_allowance(token_id).await {
                        Ok((balance, _)) => {
                            tracing::info!("  {}: {:.1} shares confirmed", label, balance);
                            if balance >= 1.0 {
                                actual_shares.push((token_id.clone(), label.clone(), balance, *neg_risk, *buy_price, market.clone()));
                            }
                        }
                        Err(e) => {
                            tracing::warn!("  {}: balance check failed: {e}", label);
                        }
                    }
                }

                if actual_shares.is_empty() {
                    tracing::warn!("No fills confirmed — aborting cluster");
                    tracing::info!("--- SCAN COMPLETE | {} ---", risk_state.summary());
                    continue;
                }

                // ── Phase 3: Rebalance to equal shares ──
                let min_shares = actual_shares.iter()
                    .map(|(_, _, s, _, _, _)| *s)
                    .fold(f64::INFINITY, f64::min);
                let min_shares = (min_shares * 100.0).floor() / 100.0; // Floor to 2dp

                tracing::info!("Rebalancing to {:.1} shares each (min across {} legs)", min_shares, actual_shares.len());

                for (token_id, label, balance, neg_risk, buy_price, market) in &actual_shares {
                    let excess = balance - min_shares;
                    if excess >= 0.5 {
                        // Sell excess shares at best bid
                        let bid = match clob.get_best_bid(token_id).await {
                            Ok(Some(b)) if b > 0.001 => b,
                            _ => {
                                tracing::warn!("  {}: no bid for excess sell", label);
                                continue;
                            }
                        };
                        let sell_label = format!("{} excess", label);
                        sell_with_retry(&clob, token_id, excess, *neg_risk, &sell_label).await;
                    }

                    // Record position with equal shares
                    let final_shares = min_shares;
                    let cost = buy_price * final_shares;
                    risk_state.record_open(OpenPosition {
                        market_id: market.market_id.clone(),
                        condition_id: market.condition_id.clone(),
                        token_id: token_id.to_string(),
                        side: "YES".to_string(),
                        shares: final_shares,
                        entry_price: *buy_price,
                        cost_usd: cost,
                        order_id: String::new(),
                        entry_time: chrono::Utc::now(),
                        event_slug: best.event_slug.clone(),
                        city: best.city_display.clone(),
                        neg_risk: *neg_risk,
                        temp_range: market.temp_range,
                        end_date: market.end_date.clone(),
                    });
                }

                // Discord
                if let Some(ref url) = discord_webhook {
                    let bucket_info: Vec<(String, f64)> = actual_shares.iter()
                        .map(|(_, label, _, _, price, _)| (label.clone(), *price))
                        .collect();
                    discord::send_cluster_buy(
                        url, &best.city_display, &best.event_slug, &best.model,
                        best.cluster_prob, best.edge, min_shares, total_cost,
                        actual_shares.len(), &bucket_info,
                    ).await;
                }

                tracing::info!(
                    "CLUSTER COMPLETE: {}/{} legs × {:.0} shares each",
                    actual_shares.len(), best.buckets.len(), min_shares,
                );

                tracing::info!("--- SCAN COMPLETE | {} ---", risk_state.summary());
            }

            // ── Status report + cluster rebalance check ──
            _ = status_timer.tick() => {
                tracing::info!("STATUS: {}", risk_state.summary());

                if risk_state.positions.is_empty() {
                    continue;
                }

                // Group positions by event_slug (they form a cluster)
                let mut clusters: std::collections::HashMap<String, Vec<OpenPosition>> = std::collections::HashMap::new();
                for pos in risk_state.positions.values() {
                    clusters.entry(pos.event_slug.clone()).or_default().push(pos.clone());
                }

                let mut forecast_changes: Vec<(String, f64, f64, f64)> = Vec::new();

                for (event_slug, positions) in &clusters {
                    let first = &positions[0];

                    let city_cfg = match city::CITIES.iter().find(|c| c.display_name == first.city) {
                        Some(c) => c,
                        None => continue,
                    };

                    let forecasts = match weather.get_daily_high_forecasts(city_cfg, 3).await {
                        Ok(f) => f,
                        Err(_) => continue,
                    };
                    let target_date = first.end_date.as_deref()
                        .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok());
                    let forecast = match target_date.and_then(|td| forecasts.iter().find(|f| f.target_date == td)) {
                        Some(f) => f,
                        None => continue,
                    };

                    // Track forecast changes
                    let fc_key = format!("{}_{}", first.city, target_date.unwrap());
                    if let Some(&old_mean) = prev_forecasts.get(&fc_key) {
                        if (forecast.mean - old_mean).abs() > 0.3 {
                            forecast_changes.push((first.city.clone(), old_mean, forecast.mean, forecast.std_dev));
                        }
                    }
                    prev_forecasts.insert(fc_key, forecast.mean);

                    // What's the OPTIMAL cluster now?
                    // For US cities: try NBM (31-model blend, already bias-corrected)
                    // For international: use ensemble mean + static bias
                    let bias = city_cfg.bias;
                    let corrected_mean = if city_cfg.model == city::ForecastModel::Gfs {
                        // Try NBM for US cities
                        match weather.get_nbm_forecast(city_cfg, 3).await {
                            Ok(nbm) => {
                                let td = target_date.unwrap();
                                nbm.iter().find(|f| f.target_date == td)
                                    .map(|f| f.high)
                                    .unwrap_or(forecast.mean + bias)
                            }
                            Err(_) => forecast.mean + bias,
                        }
                    } else {
                        forecast.mean + bias
                    };
                    let optimal_center = corrected_mean.round() as i32;
                    let is_fahrenheit = city_cfg.temp_unit == city::TempUnit::Fahrenheit;
                    let step: i32 = if is_fahrenheit { 2 } else { 1 };

                    // For Fahrenheit 2°F buckets, normalize targets to bucket LOW END
                    // so that overlap detection works correctly.
                    // E.g., if optimal center=39°F, the 3 buckets are 36-37, 38-39, 40-41
                    // represented as low ends: [36, 38, 40]
                    let optimal_targets: Vec<i32> = if is_fahrenheit {
                        let center_bucket_lo = if optimal_center % 2 == 0 { optimal_center } else { optimal_center - 1 };
                        vec![center_bucket_lo - 2, center_bucket_lo, center_bucket_lo + 2]
                    } else {
                        vec![optimal_center - 1, optimal_center, optimal_center + 1]
                    };

                    // Held targets use temp_range.0 (already the bucket low end)
                    let held_targets: Vec<i32> = positions.iter()
                        .map(|p| p.temp_range.0.round() as i32)
                        .collect();

                    // Overlap analysis (both use bucket low ends now)
                    let to_keep: Vec<i32> = held_targets.iter()
                        .filter(|t| optimal_targets.contains(t))
                        .copied()
                        .collect();
                    let to_sell: Vec<i32> = held_targets.iter()
                        .filter(|t| !optimal_targets.contains(t))
                        .copied()
                        .collect();
                    let to_buy: Vec<i32> = optimal_targets.iter()
                        .filter(|t| !held_targets.contains(t))
                        .copied()
                        .collect();

                    // Calculate current cluster prob and edge vs MARKET prices
                    let mut cluster_prob = 0.0;
                    let mut total_cost = 0.0;
                    let mut total_bid_value = 0.0;
                    let mut any_at_99 = false;

                    // Bias-correct ensemble members
                    let corrected_members: Vec<f64> = forecast.member_daily_highs.iter()
                        .map(|&t| t + bias)
                        .collect();

                    for pos in positions {
                        let prob = if pos.temp_range.0 == pos.temp_range.1 {
                            let target = pos.temp_range.0.round() as i32;
                            let count = corrected_members.iter()
                                .filter(|&&t| t.round() as i32 == target)
                                .count();
                            count as f64 / corrected_members.len().max(1) as f64
                        } else {
                            let in_range = corrected_members.iter()
                                .filter(|&&t| t >= pos.temp_range.0 && t <= pos.temp_range.1)
                                .count();
                            in_range as f64 / corrected_members.len().max(1) as f64
                        };
                        cluster_prob += prob;
                        total_cost += pos.cost_usd;

                        match clob.get_best_bid(&pos.token_id).await {
                            Ok(Some(bid)) if bid > 0.001 => {
                                total_bid_value += bid * pos.shares;
                                if bid >= 0.99 { any_at_99 = true; }
                            }
                            _ => {}
                        }
                    }
                    let cluster_prob = cluster_prob.min(1.0);
                    // Include sunk costs from rebalanced positions in P&L
                    let total_cost_with_sunk = total_cost + risk_state.sunk_costs.get(event_slug).copied().unwrap_or(0.0);
                    let cluster_pnl = total_bid_value - total_cost_with_sunk;

                    // Edge vs current market (not entry price)
                    let shares = positions[0].shares;
                    let market_cost_per_share = if shares > 0.0 { total_bid_value / shares } else { 0.0 };
                    let cluster_edge = cluster_prob - market_cost_per_share;

                    tracing::info!(
                        "CLUSTER CHECK: {} | prob={:.0}% | cost=${:.2} (sunk=${:.2}) | bids=${:.2} | edge={:+.1}% | pnl=${:+.2} | keep={:?} sell={:?} buy={:?}",
                        event_slug, cluster_prob * 100.0, total_cost_with_sunk, risk_state.sunk_costs.get(event_slug).copied().unwrap_or(0.0), total_bid_value,
                        cluster_edge * 100.0, cluster_pnl,
                        to_keep, to_sell, to_buy,
                    );

                    // Decision logic
                    if any_at_99 {
                        // Early realization — sell the winning bucket
                        tracing::info!("EARLY REALIZATION: bucket at $0.99+");
                        for pos in positions {
                            if let Ok(Some(bid)) = clob.get_best_bid(&pos.token_id).await {
                                if bid >= 0.99 {
                                    let label = format!("{}° realization", pos.temp_range.0);
                                    if let Some((fill_bid, _)) = sell_with_retry(&clob, &pos.token_id, pos.shares, pos.neg_risk, &label).await {
                                        let pnl = fill_bid * pos.shares - pos.cost_usd;
                                        risk_state.record_resolution(&pos.market_id, pnl);
                                    }
                                }
                            }
                        }
                        risk_state.save_positions();
                        if let Some(ref url) = discord_webhook {
                            discord::send_cluster_exit(url, &first.city, event_slug, "Bucket at $0.99+", cluster_pnl, total_cost, total_bid_value).await;
                        }
                    } else if to_keep.is_empty() {
                        // Zero overlap — full exit, don't try to rebalance
                        tracing::warn!("FULL EXIT: {} — no overlap with optimal cluster, selling all", event_slug);

                        let mut total_received = 0.0;
                        for pos in positions {
                            let label = format!("{}° exit", pos.temp_range.0);
                            if let Some((bid, _)) = sell_with_retry(&clob, &pos.token_id, pos.shares, pos.neg_risk, &label).await {
                                let pnl = bid * pos.shares - pos.cost_usd;
                                total_received += bid * pos.shares;
                                risk_state.record_resolution(&pos.market_id, pnl);
                            }
                        }

                        risk_state.save_positions();
                        if let Some(ref url) = discord_webhook {
                            discord::send_cluster_exit(url, &first.city, event_slug,
                                "No overlap with forecast — full exit",
                                total_received - total_cost, total_cost, total_received).await;
                        }
                    } else if to_sell.is_empty() && to_buy.is_empty() {
                        // Cluster still matches forecast — hold
                        if !forecast_changes.is_empty() {
                            if let Some(ref url) = discord_webhook {
                                let pos_refs: Vec<&OpenPosition> = positions.iter().collect();
                                discord::send_cluster_check(url, event_slug, &first.city, corrected_mean, cluster_prob, total_cost_with_sunk, total_bid_value, cluster_edge, cluster_pnl, &pos_refs, risk_state.sunk_costs.get(event_slug).copied().unwrap_or(0.0), forecast.mean, bias).await;
                            }
                        }
                    } else if !to_buy.is_empty() {
                        // Check rebalance cooldown (30 min between attempts per event)
                        let cooldown_key = event_slug.clone();
                        if let Some(last_time) = last_rebalance_time.get(&cooldown_key) {
                            if last_time.elapsed().as_secs() < 1800 {
                                tracing::debug!("Rebalance cooldown active for {} ({:.0}s ago)", event_slug, last_time.elapsed().as_secs());
                                continue;
                            }
                        }

                        // Forecast shifted — buy new legs first, then try to sell old ones
                        tracing::info!("REBALANCE: forecast shifted to {:.1}° — sell {:?}, buy {:?}", corrected_mean, to_sell, to_buy);
                        last_rebalance_time.insert(cooldown_key, std::time::Instant::now());

                        // Step 1: Buy new legs using available USDC (don't wait for sells)
                        let usdc_available = match clob.get_usdc_balance().await {
                            Ok(b) => b,
                            Err(_) => 0.0,
                        };

                        if !to_buy.is_empty() && usdc_available >= 1.0 {
                            let event = discovery::discover_events(&http, config.lookahead_days).await
                                .into_iter()
                                .find(|e| e.slug == *event_slug);

                            if let Some(event) = event {
                                let kept_shares = positions.iter()
                                    .filter(|p| to_keep.contains(&(p.temp_range.0.round() as i32)))
                                    .map(|p| p.shares)
                                    .fold(f64::INFINITY, f64::min);
                                // Floor to whole number to avoid CLOB amount rounding errors
                                let target_shares = if kept_shares.is_finite() && kept_shares >= 1.0 {
                                    kept_shares.floor().max(5.0)
                                } else {
                                    5.0
                                };

                                let mut remaining_budget = usdc_available * 0.90; // keep 10% buffer

                                for buy_target in &to_buy {
                                    let target_f = *buy_target as f64;
                                    let market = event.markets.iter().find(|m| {
                                        if m.temp_range.0 == m.temp_range.1 {
                                            (m.temp_range.0 - target_f).abs() < 0.5
                                        } else {
                                            target_f >= m.temp_range.0 && target_f <= m.temp_range.1
                                        }
                                    });

                                    let market = match market {
                                        Some(m) => m,
                                        None => {
                                            tracing::warn!("  No market found for {}°", buy_target);
                                            continue;
                                        }
                                    };

                                    let ask = match clob.get_ask_book(&market.token_id_yes).await {
                                        Ok(Some((ask, depth))) if ask < 0.95 && depth >= 5.0 => ask,
                                        _ => {
                                            tracing::warn!("  No ask for {}° or insufficient depth", buy_target);
                                            continue;
                                        }
                                    };

                                    let buy_price = ask + 0.002;
                                    let cost = buy_price * target_shares;

                                    if cost > remaining_budget {
                                        tracing::warn!("  Can't afford {}° (${:.2} > ${:.2} budget)", buy_target, cost, remaining_budget);
                                        continue;
                                    }

                                    tracing::info!("  BUY {}° @ ${:.3} × {:.0} shares = ${:.2}", buy_target, buy_price, target_shares, cost);

                                    match clob.place_order(&market.token_id_yes, buy_price, target_shares, OrderSide::Buy, OrderType::Gtc, market.neg_risk, market.fee_rate_bps).await {
                                        Ok(resp) if resp.status == "matched" || resp.status == "live" => {
                                            tracing::info!("  FILLED {}°", buy_target);
                                            remaining_budget -= cost;
                                            risk_state.record_open(OpenPosition {
                                                market_id: market.market_id.clone(),
                                                condition_id: market.condition_id.clone(),
                                                token_id: market.token_id_yes.clone(),
                                                side: "YES".to_string(),
                                                shares: target_shares,
                                                entry_price: buy_price,
                                                cost_usd: cost,
                                                order_id: resp.order_id,
                                                entry_time: chrono::Utc::now(),
                                                event_slug: event_slug.clone(),
                                                city: first.city.clone(),
                                                neg_risk: market.neg_risk,
                                                temp_range: market.temp_range,
                                                end_date: market.end_date.clone(),
                                            });
                                        }
                                        Ok(resp) => tracing::warn!("  BUY {}° NOT FILLED ({})", buy_target, resp.status),
                                        Err(e) => {
                                            tracing::error!("  BUY {}° FAILED: {e}", buy_target);
                                            if let Some(ref url) = discord_webhook {
                                                discord::send_error(url, "REBALANCE BUY", &e.to_string(), &format!("{}° {}", buy_target, first.city)).await;
                                            }
                                        }
                                    }
                                    tokio::time::sleep(Duration::from_millis(500)).await;
                                }
                            }
                        } else {
                            tracing::warn!("  Insufficient USDC (${:.2}) to buy new legs", usdc_available);
                        }

                        // Step 2: Try to sell old legs (best effort, don't block on failure)
                        for sell_target in &to_sell {
                            let pos = match positions.iter().find(|p| p.temp_range.0.round() as i32 == *sell_target) {
                                Some(p) => p,
                                None => continue,
                            };
                            let label = format!("{}°", sell_target);
                            if let Some((bid, _)) = sell_with_retry(&clob, &pos.token_id, pos.shares, pos.neg_risk, &label).await {
                                let pnl = bid * pos.shares - pos.cost_usd;
                                risk_state.record_resolution(&pos.market_id, pnl);
                            }
                        }

                        risk_state.save_positions();
                        if let Some(ref url) = discord_webhook {
                            discord::send_forecast_change(url, &forecast_changes).await;
                        }
                    }
                }

                // Discord: forecast changes
                if let Some(ref url) = discord_webhook {
                    if !forecast_changes.is_empty() {
                        discord::send_forecast_change(url, &forecast_changes).await;
                    }
                }
            }

            // ── Redeem resolved positions ──
            _ = redeem_timer.tick() => {
                // Check for positions past their end date and try to redeem
                let now = chrono::Utc::now();
                let expired: Vec<(String, String)> = risk_state.positions.iter()
                    .filter_map(|(id, pos)| {
                        if let Some(ref end) = pos.end_date {
                            // Parse end date and check if it's passed
                            if let Ok(end_dt) = chrono::DateTime::parse_from_rfc3339(end) {
                                if now > end_dt + chrono::Duration::hours(6) {
                                    return Some((id.clone(), pos.condition_id.clone()));
                                }
                            }
                            // Also try YYYY-MM-DD format
                            if let Ok(end_date) = chrono::NaiveDate::parse_from_str(end, "%Y-%m-%d") {
                                let end_dt = end_date.and_hms_opt(23, 59, 59).unwrap();
                                if now.naive_utc() > end_dt + chrono::Duration::hours(6) {
                                    return Some((id.clone(), pos.condition_id.clone()));
                                }
                            }
                        }
                        None
                    })
                    .collect();

                if !expired.is_empty() {
                    tracing::info!("REDEEM: {} positions past expiry", expired.len());
                }

                for (market_id, condition_id) in &expired {
                    if let Some(ref rlr) = simple_rlr {
                        tracing::info!("REDEEM: Attempting redeem for {}", &condition_id[..20.min(condition_id.len())]);
                        match rlr.redeem_positions(condition_id).await {
                            Ok(()) => {
                                tracing::info!("REDEEM: Success for market {}", market_id);
                                // Track payout for cluster P&L calculation
                                // Extract data first to avoid borrow conflict
                                let payout_info = risk_state.positions.get(market_id).map(|pos| {
                                    let payout = pos.shares; // $1 per share for winner
                                    let winner_label = if pos.temp_range.0 == pos.temp_range.1 {
                                        format!("{:.0}°", pos.temp_range.0)
                                    } else {
                                        format!("{:.0}-{:.0}°", pos.temp_range.0, pos.temp_range.1)
                                    };
                                    (pos.event_slug.clone(), payout, pos.cost_usd, winner_label)
                                });
                                if let Some((event_slug, payout, cost, winner_label)) = payout_info {
                                    tracing::info!(
                                        "REDEEM: {} won! ${:.2} payout ({:.0} shares × $1)",
                                        winner_label, payout, payout,
                                    );
                                    risk_state.record_payout(&event_slug, payout, cost, &winner_label);
                                }
                                risk_state.positions.remove(market_id);
                                risk_state.save_positions();
                            }
                            Err(e) => {
                                tracing::warn!("REDEEM: Failed for {}: {e}", market_id);
                                if let Some(ref url) = discord_webhook {
                                    discord::send_error(
                                        url, "REDEEM",
                                        &e.to_string(),
                                        &format!("market_id={}, condition_id={}", market_id, &condition_id[..20.min(condition_id.len())]),
                                    ).await;
                                }
                            }
                        }
                    } else {
                        tracing::info!(
                            "REDEEM: Position {} expired but no relayer configured. \
                             Redeem manually or set BUILDER_KEY/SECRET/PASSPHRASE",
                            market_id,
                        );
                    }
                }

                // ── Resolution cleanup: clean up losing positions in resolved clusters ──
                let now_cleanup = chrono::Utc::now();
                let mut event_positions: std::collections::HashMap<String, Vec<OpenPosition>> = std::collections::HashMap::new();
                for pos in risk_state.positions.values() {
                    event_positions.entry(pos.event_slug.clone()).or_default().push(pos.clone());
                }

                let mut events_to_cleanup: Vec<String> = Vec::new();
                for (event_slug, positions) in &event_positions {
                    // Only clean up if ALL remaining positions are past end_date + 12h
                    let all_expired = positions.iter().all(|p| {
                        p.end_date.as_deref()
                            .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
                            .map(|ed| {
                                let end_dt = ed.and_hms_opt(23, 59, 59).unwrap();
                                now_cleanup.naive_utc() > end_dt + chrono::Duration::hours(12)
                            })
                            .unwrap_or(false)
                    });

                    if !all_expired {
                        continue;
                    }

                    // Check if we have a recorded payout (winner was already redeemed)
                    let resolved = risk_state.resolved_payouts.get(event_slug);

                    // Also check: try to redeem remaining positions (might catch late winners)
                    let mut late_payout = 0.0;
                    let mut late_winner = String::new();
                    if let Some(ref rlr) = simple_rlr {
                        for pos in positions {
                            if pos.condition_id.is_empty() {
                                continue;
                            }
                            match rlr.redeem_positions(&pos.condition_id).await {
                                Ok(()) => {
                                    let label = if pos.temp_range.0 == pos.temp_range.1 {
                                        format!("{:.0}°", pos.temp_range.0)
                                    } else {
                                        format!("{:.0}-{:.0}°", pos.temp_range.0, pos.temp_range.1)
                                    };
                                    tracing::info!("CLEANUP: {} {} late redeem success — ${:.2}", pos.city, label, pos.shares);
                                    late_payout += pos.shares;
                                    late_winner = label;
                                }
                                Err(_) => {
                                    // Expected for losers
                                }
                            }
                        }
                    }

                    // If we have a payout (from earlier redeem or late redeem), this cluster is resolved
                    let has_payout = resolved.is_some() || late_payout > 0.0;

                    // If no payout and no resolved record: either all buckets lost, or market
                    // hasn't resolved yet. Only clean up if we're 24h+ past end_date.
                    if !has_payout {
                        let all_very_expired = positions.iter().all(|p| {
                            p.end_date.as_deref()
                                .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
                                .map(|ed| {
                                    let end_dt = ed.and_hms_opt(23, 59, 59).unwrap();
                                    now_cleanup.naive_utc() > end_dt + chrono::Duration::hours(24)
                                })
                                .unwrap_or(false)
                        });
                        if !all_very_expired {
                            continue;
                        }
                    }

                    // Calculate cluster P&L
                    let (prev_payout, prev_cost, prev_winner) = match resolved {
                        Some(info) => (info.payout, info.redeemed_cost, info.winner_label.clone()),
                        None => (0.0, 0.0, String::new()),
                    };
                    let total_payout = prev_payout + late_payout;
                    let remaining_cost: f64 = positions.iter().map(|p| p.cost_usd).sum();
                    let total_cost = remaining_cost + prev_cost;
                    let sunk = risk_state.sunk_costs.get(event_slug).copied().unwrap_or(0.0);
                    let net_pnl = total_payout - total_cost - sunk;

                    let winner_label = if !late_winner.is_empty() {
                        late_winner.clone()
                    } else {
                        prev_winner.clone()
                    };

                    let first = &positions[0];
                    tracing::info!(
                        "RESOLVED: {} {} | payout=${:.2} | cost=${:.2} (sunk=${:.2}) | P&L=${:+.2} | winner={}",
                        first.city, event_slug, total_payout, total_cost + sunk, sunk, net_pnl,
                        if winner_label.is_empty() { "none" } else { &winner_label },
                    );

                    // Discord notification
                    if let Some(ref url) = discord_webhook {
                        let mut buckets_info: Vec<(String, f64, f64, bool)> = positions.iter()
                            .map(|p| {
                                let label = if p.temp_range.0 == p.temp_range.1 {
                                    format!("{:.0}°", p.temp_range.0)
                                } else {
                                    format!("{:.0}-{:.0}°", p.temp_range.0, p.temp_range.1)
                                };
                                let is_winner = label == winner_label;
                                (label, p.entry_price, p.shares, is_winner)
                            })
                            .collect();

                        // Include the already-redeemed winner if it was tracked
                        if prev_payout > 0.0 && !prev_winner.is_empty() {
                            let winner_shares = prev_payout; // payout = shares × $1
                            let winner_price = if winner_shares > 0.0 { prev_cost / winner_shares } else { 0.0 };
                            buckets_info.push((prev_winner.clone(), winner_price, winner_shares, true));
                        }

                        // Sort by label for display
                        buckets_info.sort_by(|a, b| a.0.cmp(&b.0));

                        discord::send_cluster_resolution(
                            url, &first.city, event_slug,
                            if winner_label.is_empty() { None } else { Some(&winner_label) },
                            total_cost, sunk, total_payout, &buckets_info,
                        ).await;
                    }

                    events_to_cleanup.push(event_slug.clone());
                }

                for event_slug in &events_to_cleanup {
                    risk_state.cleanup_resolved_event(event_slug);
                    tracing::info!("CLEANUP: Removed all positions for {}", event_slug);
                }
            }

            // ── Discord heartbeat (every 30 min) ──
            _ = discord_heartbeat.tick() => {
                // Sync position shares with on-chain before reporting
                let market_ids: Vec<String> = risk_state.positions.keys().cloned().collect();
                let mut any_changed = false;
                for market_id in &market_ids {
                    if let Some(pos) = risk_state.positions.get_mut(market_id) {
                        if let Ok((balance, _)) = clob.get_balance_allowance(&pos.token_id).await {
                            if (balance - pos.shares).abs() > 0.1 {
                                tracing::info!("SYNC: {} {} {:.1} → {:.1} shares", pos.city, pos.temp_range.0, pos.shares, balance);
                                pos.cost_usd = pos.entry_price * balance;
                                pos.shares = balance;
                                any_changed = true;
                            }
                        }
                    }
                }
                risk_state.positions.retain(|_, p| p.shares >= 0.5);
                if any_changed {
                    risk_state.save_positions();
                }

                if let Some(ref url) = discord_webhook {
                    if !risk_state.positions.is_empty() {
                        // Group by event and send cluster check for each
                        let mut clusters: std::collections::HashMap<String, Vec<OpenPosition>> = std::collections::HashMap::new();
                        for pos in risk_state.positions.values() {
                            clusters.entry(pos.event_slug.clone()).or_default().push(pos.clone());
                        }
                        for (slug, positions) in &clusters {
                            let first = &positions[0];
                            let city_cfg = city::CITIES.iter().find(|c| c.display_name == first.city);
                            let city_bias = city_cfg.map(|c| c.bias).unwrap_or(0.0);
                            let raw_forecast_mean = match city_cfg {
                                Some(c) => weather.get_daily_high_forecasts(c, 3).await
                                    .ok()
                                    .and_then(|fs| {
                                        let td = first.end_date.as_deref()
                                            .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok());
                                        td.and_then(|td| fs.iter().find(|f| f.target_date == td).map(|f| f.mean))
                                    })
                                    .unwrap_or(0.0),
                                None => 0.0,
                            };
                            let forecast_mean = raw_forecast_mean + city_bias;

                            let total_cost: f64 = positions.iter().map(|p| p.cost_usd).sum();
                            let mut total_bids = 0.0;
                            let mut cluster_prob = 0.0;

                            // Get forecast for probability calculation
                            if let Some(c) = city_cfg {
                                if let Ok(forecasts) = weather.get_daily_high_forecasts(c, 3).await {
                                    let td = first.end_date.as_deref()
                                        .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok());
                                    if let Some(forecast) = td.and_then(|td| forecasts.iter().find(|f| f.target_date == td)) {
                                        for pos in positions.iter() {
                                            let prob = if pos.temp_range.0 == pos.temp_range.1 {
                                                let target = pos.temp_range.0.round() as i32;
                                                let count = forecast.member_daily_highs.iter()
                                                    .filter(|&&t| t.round() as i32 == target)
                                                    .count();
                                                count as f64 / forecast.member_daily_highs.len() as f64
                                            } else {
                                                forecast.probability_in_range(pos.temp_range.0, pos.temp_range.1)
                                            };
                                            cluster_prob += prob;
                                        }
                                        cluster_prob = cluster_prob.min(1.0);
                                    }
                                }
                            }

                            for pos in positions.iter() {
                                if let Ok(Some(bid)) = clob.get_best_bid(&pos.token_id).await {
                                    total_bids += bid * pos.shares;
                                }
                            }

                            let shares = positions[0].shares.max(1.0);
                            let cost_per_share: f64 = positions.iter().map(|p| p.entry_price).sum();
                            let cluster_edge = cluster_prob - cost_per_share;

                            let pos_refs: Vec<&OpenPosition> = positions.iter().collect();

                            let sunk = risk_state.sunk_costs.get(slug).copied().unwrap_or(0.0);
                            let total_cost_with_sunk = total_cost + sunk;
                            discord::send_cluster_check(
                                url, slug, &first.city, forecast_mean,
                                cluster_prob, total_cost_with_sunk, total_bids,
                                cluster_edge, total_bids - total_cost_with_sunk, &pos_refs,
                                sunk, raw_forecast_mean, city_bias,
                            ).await;
                        }
                    }
                }
            }

            // ── Graceful shutdown ──
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Shutting down...");
                tracing::info!("FINAL: {}", risk_state.summary());
                if !risk_state.positions.is_empty() {
                    tracing::info!("Open positions:");
                    for p in risk_state.positions.values() {
                        tracing::info!(
                            "  {} {} {:?} — {:.0} shares @ ${:.3} (${:.2})",
                            p.city, p.side, p.temp_range, p.shares, p.entry_price, p.cost_usd,
                        );
                    }
                }
                break;
            }
        }
    }

    Ok(())
}
