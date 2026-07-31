mod approval;
mod metar_log;
mod city;
mod clob;
mod config;
mod discord;
mod discovery;
mod risk;
mod simple_relayer;
mod weather_client;
mod nomads;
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
    fee_rate_bps: u32,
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

        match clob.place_order(token_id, bid, shares, OrderSide::Sell, OrderType::Gtc, neg_risk, fee_rate_bps).await {
            Ok(resp) if resp.status == "matched" || resp.status == "live" || resp.status == "delayed" => {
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

    // Approval is already set on-chain from previous runs — no need to re-approve on every startup.
    // The setApprovalForAll persists forever once confirmed.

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
    // Per-city webhooks: DISCORD_WEBHOOK_DALLAS, DISCORD_WEBHOOK_MIAMI, etc.
    // Falls back to DISCORD_WEBHOOK_URL if city-specific not set.
    let discord_webhooks: std::collections::HashMap<String, String> = {
        let mut map = std::collections::HashMap::new();
        for city in crate::city::CITIES {
            let env_key = format!("DISCORD_WEBHOOK_{}", city.display_name.to_uppercase().replace(' ', "_"));
            if let Ok(url) = std::env::var(&env_key) {
                map.insert(city.display_name.to_string(), url);
                tracing::info!("Discord: {} → custom webhook", city.display_name);
            }
        }
        map
    };
    if discord_webhook.is_some() {
        tracing::info!("Discord notifications: ENABLED (default + {} city-specific)", discord_webhooks.len());
    }

    // Helper closure: get webhook URL for a city (city-specific or default)
    let get_webhook = |city: &str| -> Option<String> {
        discord_webhooks.get(city).cloned()
            .or_else(|| discord_webhook.clone())
    };

    let http = reqwest::Client::new();
    let mut weather = WeatherClient::new(600); // 10min cache — check for new model runs frequently
    let mut risk_state = RiskState::new(config.initial_capital);
    // Track previous forecast means to detect changes
    let mut prev_forecasts: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    // Forecast history: track HRRR values over time for empirical sigma computation
    let mut forecast_history: weather_signal::ForecastHistory = std::collections::HashMap::new();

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
    /// Last Discord-reported state per cluster, to suppress duplicate notifications.
    #[derive(Clone)]
    struct LastDiscordState {
        forecast_mean: f64,
        cluster_prob: f64,
        edge: f64,
    }
    let mut last_discord: std::collections::HashMap<String, LastDiscordState> = std::collections::HashMap::new();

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
                // No rebalancing — all free USDC is available for new trades
                // Keep a small $2 buffer for gas/fees
                let available_for_new = (usdc_balance - 2.0).max(0.0);

                let skip_new_trades = available_for_new < 1.0;
                if skip_new_trades {
                    tracing::info!("Budget low (${:.2} available) — scan only, no new trades", available_for_new);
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

                // Fetch HRRR deterministic forecasts for cities with HRRR calibration
                let mut hrrr_forecasts: Vec<(String, weather_client::DeterministicForecast)> = Vec::new();
                let mut hrrr_cities_fetched = std::collections::HashSet::new();
                for event in &events {
                    if event.city.use_hrrr && !hrrr_cities_fetched.contains(event.city.slug_name) {
                        hrrr_cities_fetched.insert(event.city.slug_name.to_string());
                        match weather.get_hrrr_forecast(event.city, 3).await {
                            Ok(forecasts) => {
                                for f in &forecasts {
                                    tracing::info!(
                                        "{} {} HRRR high: {:.1}",
                                        event.city.display_name, f.target_date, f.high,
                                    );
                                }
                                for f in forecasts {
                                    hrrr_forecasts.push((event.city.slug_name.to_string(), f));
                                }
                            }
                            Err(e) => tracing::debug!("HRRR fetch failed for {}: {e}", event.city.display_name),
                        }
                    }
                }
                if !hrrr_forecasts.is_empty() {
                    tracing::info!("Fetched {} HRRR forecasts for {} cities", hrrr_forecasts.len(), hrrr_cities_fetched.len());
                }

                // Load NOMADS HRRR run data (written by hrrr_fetch.py cron job).
                // This gives us independent model runs with proper empirical sigma.
                let nomads_data = nomads::load_nomads_data("/opt/polymarket-weather/hrrr_runs.csv");
                if !nomads_data.is_empty() {
                    tracing::info!("Loaded NOMADS data for {} city-date pairs", nomads_data.len());
                }

                // For HRRR cities, prefer NOMADS sigma over Open-Meteo polling.
                // Update forecast_history with NOMADS-derived values so
                // build_cluster_signal picks them up via empirical_sigma.
                let today = chrono::Utc::now().date_naive();
                forecast_history.clear();
                for ((city, target), nd) in &nomads_data {
                    if *target >= today && nd.n_runs >= 2 {
                        let key = (city.clone(), *target);
                        // Synthesize history entries that reproduce the NOMADS sigma.
                        // build_cluster_signal computes std_dev of these values.
                        let history = forecast_history.entry(key).or_insert_with(Vec::new);
                        history.push(nd.center + nd.sigma);
                        history.push(nd.center - nd.sigma);
                        // Add more entries at center to weight the mean correctly
                        for _ in 0..4 {
                            history.push(nd.center);
                        }
                    }
                }

                // Open-Meteo fallback disabled — using NOMADS only for now
                // to verify NOMADS execution is working correctly.

                // Log forecast snapshots for ALL cities — lead-time accuracy analysis
                {
                    let today = chrono::Utc::now().date_naive();
                    let log_path = "/opt/polymarket-weather/forecast_snapshots.csv";
                    let file_exists = std::path::Path::new(log_path).exists();
                    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(log_path) {
                        use std::io::Write;
                        if !file_exists {
                            let _ = writeln!(file, "logged_at,city,station,model,target_date,lead_days,hrrr_high,ensemble_mean,ensemble_std");
                        }
                        let now = chrono::Utc::now().to_rfc3339();
                        // Log ensemble forecasts for all cities
                        let mut logged: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
                        for (slug, ef) in &city_forecasts {
                            let key = (slug.clone(), ef.target_date.to_string());
                            if logged.contains(&key) { continue; }
                            logged.insert(key);

                            let lead = (ef.target_date - today).num_days();
                            let city_cfg = crate::city::CITIES.iter().find(|c| c.slug_name == slug.as_str());
                            let city_name = city_cfg.map(|c| c.display_name).unwrap_or("?");
                            let station = city_cfg.map(|c| c.station).unwrap_or("?");
                            let model = city_cfg.map(|c| match c.model {
                                city::ForecastModel::Gfs => "GFS",
                                city::ForecastModel::Ecmwf => "ECMWF",
                            }).unwrap_or("?");

                            // Find HRRR if available for this city+date
                            let hrrr_high = hrrr_forecasts.iter()
                                .find(|(s, f)| s == slug && f.target_date == ef.target_date)
                                .map(|(_, f)| f.high);

                            let hrrr_str = hrrr_high.map(|h| format!("{:.1}", h)).unwrap_or_default();
                            let _ = writeln!(file, "{},{},{},{},{},{},{},{:.1},{:.2}",
                                now, city_name, station, model, ef.target_date, lead,
                                hrrr_str, ef.mean, ef.std_dev);
                        }
                    }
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
                // Build NOMADS runs map for MC probability
                let mut nomads_runs_map: weather_signal::NomadsRuns = std::collections::HashMap::new();
                for ((city, target), nd) in &nomads_data {
                    if nd.n_runs >= 2 {
                        // We don't have individual run values here, but we can reconstruct
                        // from the CSV. For now, read directly from the CSV.
                        // The nomads module already parsed them — let's store runs in NomadsData.
                    }
                }
                // Read NOMADS runs directly from CSV for MC
                {
                    let contents = std::fs::read_to_string("/opt/polymarket-weather/hrrr_runs.csv").unwrap_or_default();
                    for line in contents.lines().skip(1) {
                        let fields: Vec<&str> = line.split(',').collect();
                        if fields.len() >= 7 {
                            let city = fields[3].to_string();
                            let target_str = fields[5];
                            if let (Ok(temp), Ok(target_date)) = (
                                fields[6].parse::<f64>(),
                                chrono::NaiveDate::parse_from_str(target_str, "%Y-%m-%d"),
                            ) {
                                if target_date >= today {
                                    nomads_runs_map.entry((city, target_date))
                                        .or_default()
                                        .push(temp);
                                }
                            }
                        }
                    }
                }
                if !nomads_runs_map.is_empty() {
                    tracing::info!("Loaded NOMADS runs for {} city-date pairs (MC mode)", nomads_runs_map.len());
                }

                let cluster_signals = weather_signal::find_cluster_signals(&config, &events, &city_forecasts, &books, &nbm_forecasts, &hrrr_forecasts, &forecast_history, &nomads_runs_map);

                // Log full orderbook snapshot for future backtesting with real prices
                {
                    let snap_path = "/opt/polymarket-weather/orderbook_snapshots.csv";
                    let file_exists = std::path::Path::new(snap_path).exists();
                    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(snap_path) {
                        use std::io::Write;
                        if !file_exists {
                            let _ = writeln!(file, "logged_at,city,target_date,days_to_resolution,bucket_lo,bucket_hi,yes_price,best_ask,ask_depth,best_bid,mc_prob,gauss_prob,hrrr_latest,nomads_sigma,n_runs");
                        }
                        let now = chrono::Utc::now().to_rfc3339();
                        for event in &events {
                            if !event.city.use_hrrr && event.city.display_name != "London" && event.city.display_name != "Ankara" { continue; }
                            let days = (event.target_date - today).num_days();
                            if days < 0 || days > 2 { continue; }

                            // Get NOMADS info for this event
                            let nomads_key = (event.city.slug_name.to_string(), event.target_date);
                            let runs = nomads_runs_map.get(&nomads_key);
                            let nd = nomads_data.get(&nomads_key);
                            let hrrr_latest = nd.map(|n| n.center).unwrap_or(0.0);
                            let nomads_sigma = nd.map(|n| n.sigma).unwrap_or(0.0);
                            let n_runs = nd.map(|n| n.n_runs).unwrap_or(0);

                            for market in &event.markets {
                                let (lo, hi) = market.temp_range;
                                let book = books.get(&market.token_id_yes);
                                let (best_ask, ask_depth) = book
                                    .map(|b| (b.best_ask, b.ask_depth))
                                    .unwrap_or((0.0, 0.0));

                                // Get best bid
                                let best_bid = 0.0; // bid not fetched during scan, only in status timer

                                // MC probability
                                let mc_p = runs
                                    .filter(|r| r.len() >= 2)
                                    .map(|r| weather_signal::mc_bucket_probability(r, market.temp_range, 1.5))
                                    .unwrap_or(0.0);

                                // Gaussian probability
                                let gauss_sigma = nd.map(|n| n.sigma).unwrap_or(2.0);
                                let gauss_p = weather_signal::calibrated_bucket_probability(
                                    hrrr_latest, gauss_sigma, 1.0, market.temp_range,
                                );

                                let _ = writeln!(file,
                                    "{},{},{},{},{},{},{:.4},{:.4},{:.1},{:.4},{:.4},{:.4},{:.1},{:.2},{}",
                                    now, event.city.display_name, event.target_date, days,
                                    lo, hi, market.yes_price, best_ask, ask_depth, best_bid,
                                    mc_p, gauss_p, hrrr_latest, nomads_sigma, n_runs,
                                );
                            }
                        }
                    }
                }

                // Only trade cities with HRRR calibration (Miami for now)
                // Allowed cities: US HRRR cities + London and Ankara (high accuracy ECMWF)
                let allowed_cities: std::collections::HashSet<&str> = crate::city::CITIES.iter()
                    .filter(|c| c.use_hrrr || c.display_name == "London" || c.display_name == "Ankara")
                    .map(|c| c.display_name)
                    .collect();

                // For HRRR-calibrated cities (Miami): buy any cluster regardless of edge
                // For other cities: require min_edge threshold
                let tradeable: Vec<_> = cluster_signals.iter()
                    .filter(|s| {
                        if s.buckets.len() >= 2 && s.buckets.iter().all(|b| b.ask_depth >= 5.0) {
                            if allowed_cities.contains(s.city_display.as_str()) {
                                true // Miami: buy any cluster with 2+ buckets and liquidity
                            } else {
                                s.is_tradeable(config.min_edge)
                            }
                        } else {
                            false
                        }
                    })
                    .collect();

                tracing::info!(
                    "Clusters: {} total, {} tradeable (edge >= {:.0}%)",
                    cluster_signals.len(), tradeable.len(), config.min_edge * 100.0,
                );

                // Log signals with MC vs Gaussian comparison
                for sig in &cluster_signals {
                    if allowed_cities.contains(sig.city_display.as_str()) {
                        let bucket_labels: Vec<String> = sig.buckets.iter()
                            .map(|b| format!("{}@${:.2}(p={:.0}%)", b.market.bucket_label, b.ask_price, b.prob * 100.0))
                            .collect();
                        // Check if MC was used
                        let runs_key = (sig.city_display.to_lowercase(),
                            chrono::Utc::now().date_naive() + chrono::Duration::days(sig.days_to_resolution));
                        let mc_mode = nomads_runs_map.get(&runs_key).map(|r| r.len() >= 2).unwrap_or(false);
                        let mode_label = if mc_mode { "MC" } else { "Gauss" };

                        // Compute Gaussian comparison for monitoring
                        let gauss_info = if mc_mode {
                            let nd = nomads_data.get(&runs_key);
                            if let Some(nd) = nd {
                                let mut gauss_buckets = Vec::new();
                                for b in &sig.buckets {
                                    let gp = weather_signal::calibrated_bucket_probability(
                                        nd.center, nd.sigma, 1.0, b.market.temp_range,
                                    );
                                    gauss_buckets.push(format!("{:.0}%", gp * 100.0));
                                }
                                format!(" | Gauss=[{}]", gauss_buckets.join(","))
                            } else {
                                String::new()
                            }
                        } else {
                            String::new()
                        };

                        tracing::info!(
                            "SIGNAL: {} {} | d={} | {} | cost=${:.3} | edge={:.1}% | prob={:.0}% | [{}]{}",
                            sig.city_display, sig.event_slug,
                            sig.days_to_resolution, mode_label, sig.combined_cost,
                            sig.edge * 100.0, sig.cluster_prob * 100.0,
                            bucket_labels.join(", "), gauss_info,
                        );
                    }
                }

                // Log top 5 for visibility
                for (i, sig) in tradeable.iter().take(5).enumerate() {
                    let buckets_str: Vec<String> = sig.buckets.iter()
                        .map(|b| format!("{}@${:.3}(ask) {:.0}dep", b.market.bucket_label, b.ask_price, b.ask_depth))
                        .collect();
                    tracing::info!(
                        "  #{}: {} {} | score={:.3} | edge={:.1}% | prob={:.0}% | d={} | cost=${:.3} | buckets=[{}]",
                        i + 1, sig.city_display, sig.event_slug,
                        sig.score, sig.edge * 100.0, sig.cluster_prob * 100.0,
                        sig.days_to_resolution, sig.combined_cost,
                        buckets_str.join(", "),
                    );
                }

                if skip_new_trades {
                    tracing::info!("--- SCAN COMPLETE | {} ---", risk_state.summary());
                    continue;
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

                    // Only buy cities with HRRR calibration
                    if !allowed_cities.contains(sig.city_display.as_str()) {
                        continue;
                    }

                    // Only buy if the signal used a real forecast model
                    // US cities: HRRR or NBM. International: ECMWF+bias is acceptable.
                    if sig.model == "GFS+bias" {
                        tracing::info!("  Skip {}: model={} (GFS+bias fallback)", sig.city_display, sig.model);
                        continue;
                    }

                    // Only buy d-1 events. Buy as early as possible (d-1 00z has
                    // best hit rate and prices don't get cheaper by waiting).
                    // d-0: skip (too expensive, market already priced in)
                    // d-2+: skip (not enough forecast accuracy)
                    if sig.days_to_resolution != 1 {
                        continue;
                    }

                    // Compute realistic cost: 3¢ buffer + $1.10 minimum scaling per bucket
                    let min_shares = 8.0f64;
                    let mut real_cost = 0.0;
                    let mut min_payout = f64::INFINITY; // smallest bucket payout (worst-case win)
                    for b in &sig.buckets {
                        let buy_price = b.ask_price + 0.03;
                        let actual_shares = {
                            let min_for_clob = (1.10 / buy_price).ceil();
                            min_shares.max(min_for_clob)
                        };
                        real_cost += buy_price * actual_shares;
                        let payout = actual_shares * 1.0;
                        if payout < min_payout { min_payout = payout; }
                    }

                    // Skip if cost >= minimum payout — worst-case win still loses money
                    if real_cost >= min_payout {
                        tracing::info!("  Skip {}: cost ${:.2} >= ${:.2} min payout", sig.city_display, real_cost, min_payout);
                        continue;
                    }

                    if real_cost <= available_for_new {
                        tracing::info!(
                            "Selected: {} | total ${:.2} (min payout ${:.2})",
                            sig.city_display, real_cost, min_payout,
                        );
                        best = Some(*sig);
                        shares_each = min_shares;
                        total_cost = real_cost;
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

                // ── Phase 1: Place GTC orders, track as pending, poll for fills ──
                // GTC orders may return "delayed" (3-second matching delay on weather markets).
                // We place ONE order per bucket, then poll getOrder to check size_matched.
                // Never retry or place a second order on the same token.
                let mut pending_orders: Vec<(String, String, String, f64, bool, f64, crate::discovery::WeatherSubMarket)> = Vec::new();
                // (token_id, label, order_id, requested_shares, neg_risk, buy_price, market)

                for bucket in &best.buckets {
                    let token_id = &bucket.market.token_id_yes;
                    if token_id.is_empty() {
                        continue;
                    }

                    let buy_price = bucket.ask_price + 0.03; // 3-cent buffer
                    let actual_shares = {
                        let min_for_clob = (1.10 / buy_price).ceil();
                        shares_each.max(min_for_clob)
                    };

                    tracing::info!(
                        "  BUY {} @ ${:.3} (ask+3¢) × {:.0} sh = ${:.2}",
                        bucket.market.bucket_label, buy_price,
                        actual_shares, buy_price * actual_shares,
                    );

                    match clob.place_order(
                        token_id, buy_price, actual_shares,
                        OrderSide::Buy, OrderType::Gtc,
                        bucket.market.neg_risk, bucket.market.fee_rate_bps,
                    ).await {
                        Ok(resp) => {
                            tracing::info!("  ORDER {} → {} (status={})",
                                bucket.market.bucket_label,
                                &resp.order_id[..16.min(resp.order_id.len())],
                                resp.status);
                            pending_orders.push((
                                token_id.to_string(),
                                bucket.market.bucket_label.clone(),
                                resp.order_id,
                                actual_shares,
                                bucket.market.neg_risk,
                                buy_price,
                                bucket.market.clone(),
                            ));
                        }
                        Err(e) => {
                            tracing::error!("  {} order error: {e}", bucket.market.bucket_label);
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(300)).await;
                }

                if pending_orders.is_empty() {
                    tracing::warn!("No orders placed — aborting");
                    tracing::info!("--- SCAN COMPLETE | {} ---", risk_state.summary());
                    continue;
                }

                // ── Phase 2: Wait for delayed matching, then poll each order ──
                // Wait longer for delayed matching — fills can arrive in multiple tranches over 15-30s
                tracing::info!("Waiting 30s for delayed matching...");
                tokio::time::sleep(Duration::from_secs(30)).await;

                let mut confirmed: Vec<(String, String, f64, bool, f64, crate::discovery::WeatherSubMarket)> = Vec::new();

                for (token_id, label, order_id, requested_shares, neg_risk, buy_price, market) in &pending_orders {
                    match clob.get_order(order_id).await {
                        Ok(order_data) => {
                            let size_matched = order_data.get("size_matched")
                                .or_else(|| order_data.get("sizeMatched"))
                                .and_then(|v| v.as_str().and_then(|s| s.parse::<f64>().ok())
                                    .or_else(|| v.as_f64()))
                                .unwrap_or(0.0);
                            let status = order_data.get("status")
                                .and_then(|v| v.as_str())
                                .unwrap_or("unknown");

                            // Estimate actual fill price: our limit was ask + 3¢ buffer,
                            // but fills happen at the ask, not our limit. Subtract the buffer.
                            let actual_price = (*buy_price - 0.03).max(0.01);

                            tracing::info!("  {} → size_matched={:.1} price={:.3} status={}", label, size_matched, actual_price, status);

                            if size_matched >= 1.0 {
                                confirmed.push((
                                    token_id.clone(),
                                    label.clone(),
                                    size_matched,
                                    *neg_risk,
                                    actual_price,
                                    market.clone(),
                                ));
                            } else {
                                // Not filled — cancel the resting order
                                tracing::info!("  {} not filled, cancelling", label);
                                let _ = clob.cancel_order(order_id).await;
                            }
                        }
                        Err(e) => {
                            tracing::warn!("  {} poll failed: {e}, cancelling", label);
                            let _ = clob.cancel_order(order_id).await;
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(300)).await;
                }

                if confirmed.is_empty() {
                    tracing::warn!("No FOK fills — aborting cluster");
                    tracing::info!("--- SCAN COMPLETE | {} ---", risk_state.summary());
                    continue;
                }

                // ── Phase 2: Record positions (FOK matched = filled, no settlement wait needed) ──
                for (token_id, label, shares, neg_risk, buy_price, market) in &confirmed {
                    let cost = buy_price * shares;
                    risk_state.record_open(OpenPosition {
                        market_id: market.market_id.clone(),
                        condition_id: market.condition_id.clone(),
                        token_id: token_id.to_string(),
                        side: "YES".to_string(),
                        shares: *shares,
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
                    tracing::info!("  RECORDED: {} {:.1} shares @ ${:.3} (${:.2})", label, shares, buy_price, cost);
                }

                // Discord
                if let Some(ref url) = get_webhook(&best.city_display) {
                    let actual_total: f64 = confirmed.iter().map(|(_, _, s, _, p, _)| p * s).sum();
                    // Build per-bucket info with edge (prob - ask_price)
                    let bucket_info: Vec<(String, f64, f64, f64)> = confirmed.iter()
                        .map(|(_, label, shares, _, price, market)| {
                            let edge = best.buckets.iter()
                                .find(|b| b.market.market_id == market.market_id)
                                .map(|b| b.prob - b.ask_price)
                                .unwrap_or(0.0);
                            (label.clone(), *shares, *price, edge)
                        })
                        .collect();
                    // Build sigma info string from NOMADS data
                    let sigma_info = {
                        let nomads_key = (best.city_display.to_lowercase(), best.timestamp.date_naive() + chrono::Duration::days(best.days_to_resolution));
                        match nomads_data.get(&nomads_key) {
                            Some(nd) if nd.n_runs >= 2 => format!("NOMADS {}-run \u{03c3}={:.1}\u{00b0}F", nd.n_runs, nd.sigma),
                            _ => format!("default \u{03c3}=2.0\u{00b0}F"),
                        }
                    };
                    discord::send_cluster_buy(
                        url, &best.city_display, &best.event_slug, &best.model,
                        best.cluster_prob, actual_total,
                        confirmed.len(), best.buckets.len(), &bucket_info,
                        best.days_to_resolution, &sigma_info,
                    ).await;
                }

                tracing::info!(
                    "CLUSTER COMPLETE: {}/{} legs confirmed on-chain",
                    confirmed.len(), best.buckets.len(),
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

                let mut forecast_changes: Vec<(String, String, f64, f64, f64)> = Vec::new(); // (city, date, old, new, std)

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
                        // Only notify if forecast shifted by a full bucket (2°F or 1°C)
                        let bucket_width = if city_cfg.temp_unit == city::TempUnit::Fahrenheit { 2.0 } else { 1.0 };
                        if (forecast.mean - old_mean).abs() >= bucket_width {
                            let date_str = target_date.unwrap().format("%b %d").to_string();
                            forecast_changes.push((first.city.clone(), date_str, old_mean, forecast.mean, forecast.std_dev));
                        }
                    }
                    prev_forecasts.insert(fc_key, forecast.mean);

                    // ── Compute optimal dynamic cluster using same logic as scan ──
                    let td = target_date.unwrap();
                    let today_for_days = chrono::Utc::now().date_naive();
                    let days_to_resolution = (td - today_for_days).num_days();

                    // Fetch NBM for US cities
                    let nbm_forecast = if city_cfg.model == city::ForecastModel::Gfs {
                        weather.get_nbm_forecast(city_cfg, 3).await
                            .ok()
                            .and_then(|nbm| nbm.into_iter().find(|f| f.target_date == td))
                    } else {
                        None
                    };

                    // Fetch HRRR for cities with calibration
                    let hrrr_forecast = if city_cfg.use_hrrr {
                        weather.get_hrrr_forecast(city_cfg, 3).await
                            .ok()
                            .and_then(|hrrr| hrrr.into_iter().find(|f| f.target_date == td))
                    } else {
                        None
                    };

                    // Discover the event to get current markets and build optimal cluster
                    let rebal_event = discovery::discover_events(&http, config.lookahead_days).await
                        .into_iter()
                        .find(|e| e.slug == *event_slug);

                    // Fetch order books for all markets in this event
                    let rebal_books = if let Some(ref ev) = rebal_event {
                        let mut bks = std::collections::HashMap::new();
                        for m in &ev.markets {
                            if let Ok(Some((ask, depth))) = clob.get_ask_book(&m.token_id_yes).await {
                                bks.insert(m.token_id_yes.clone(), weather_signal::BookData {
                                    token_id: m.token_id_yes.clone(),
                                    best_ask: ask,
                                    ask_depth: depth,
                                });
                            }
                        }
                        bks
                    } else {
                        std::collections::HashMap::new()
                    };

                    // Build optimal cluster using dynamic expansion
                    let empirical_sigma = rebal_event.as_ref().and_then(|ev| {
                        let key = (ev.city.slug_name.to_string(), ev.target_date);
                        forecast_history.get(&key).and_then(|vals| {
                            if vals.len() >= 6 {
                                let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                                let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
                                Some(var.sqrt().max(0.5))
                            } else {
                                None
                            }
                        })
                    });
                    let rebal_runs: Option<&[f64]> = None; // MC not needed for status checks
                    let optimal_signal = rebal_event.as_ref().and_then(|ev| {
                        weather_signal::build_cluster_signal(
                            &config, ev, forecast, &rebal_books,
                            nbm_forecast.as_ref(), hrrr_forecast.as_ref(), days_to_resolution,
                            empirical_sigma, rebal_runs,
                        )
                    });

                    // Extract optimal targets (bucket low ends) from the dynamic signal
                    let optimal_targets: Vec<i32> = match &optimal_signal {
                        Some(sig) => sig.buckets.iter()
                            .map(|b| b.market.temp_range.0.round() as i32)
                            .collect(),
                        None => Vec::new(),
                    };

                    let corrected_mean = optimal_signal.as_ref()
                        .map(|s| s.forecast_mean)
                        .unwrap_or(forecast.mean + city_cfg.bias);

                    // Held targets use temp_range.0 (already the bucket low end)
                    let held_targets: Vec<i32> = positions.iter()
                        .map(|p| p.temp_range.0.round() as i32)
                        .collect();

                    // Overlap analysis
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

                    // Per-bucket monitoring with MC probability and edge tracking
                    let mut total_cost = 0.0;
                    let mut total_bid_value = 0.0;
                    let mut any_at_99 = false;
                    let mut bucket_details: Vec<String> = Vec::new();
                    let mut cluster_mc_prob = 0.0;
                    let mut cluster_gauss_prob = 0.0;

                    // Get NOMADS runs for MC probability
                    let nomads_key = (city_cfg.slug_name.to_string(), td);
                    let nomads_runs_for_check: Option<Vec<f64>> = {
                        let contents = std::fs::read_to_string("/opt/polymarket-weather/hrrr_runs.csv").unwrap_or_default();
                        let mut runs = Vec::new();
                        for line in contents.lines().skip(1) {
                            let fields: Vec<&str> = line.split(',').collect();
                            if fields.len() >= 7 && fields[3] == city_cfg.slug_name && fields[5] == td.to_string() {
                                if let Ok(temp) = fields[6].parse::<f64>() {
                                    runs.push(temp);
                                }
                            }
                        }
                        if runs.len() >= 2 { Some(runs) } else { None }
                    };

                    // Gaussian sigma from NOMADS or fallback
                    let gauss_sigma = nomads_runs_for_check.as_ref()
                        .map(|runs| {
                            let mean = runs.iter().sum::<f64>() / runs.len() as f64;
                            let var = runs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (runs.len() - 1) as f64;
                            var.sqrt().max(0.5)
                        })
                        .unwrap_or(2.0);

                    let nomads_info = nomads_runs_for_check.as_ref()
                        .map(|runs| format!("{} runs, σ={:.1}°F", runs.len(), gauss_sigma))
                        .unwrap_or_else(|| "no NOMADS".to_string());

                    // Per-position data collection
                    struct BucketInfo {
                        label: String,
                        shares: f64,
                        entry: f64,
                        bid: f64,
                        mc_p: f64,
                        gauss_p: f64,
                        pnl: f64,
                    }
                    let mut bucket_infos: Vec<BucketInfo> = Vec::new();

                    for pos in positions {
                        let mc_prob = nomads_runs_for_check.as_ref()
                            .map(|runs| weather_signal::mc_bucket_probability(runs, pos.temp_range, 1.5))
                            .unwrap_or(0.0);
                        let gauss_prob = weather_signal::calibrated_bucket_probability(
                            corrected_mean, gauss_sigma, 1.0, pos.temp_range,
                        );

                        cluster_mc_prob += mc_prob;
                        cluster_gauss_prob += gauss_prob;
                        total_cost += pos.cost_usd;

                        let bid = match clob.get_best_bid(&pos.token_id).await {
                            Ok(Some(bid)) if bid > 0.001 => {
                                total_bid_value += bid * pos.shares;
                                if bid >= 0.99 { any_at_99 = true; }
                                bid
                            }
                            _ => 0.0,
                        };

                        let pnl = bid * pos.shares - pos.cost_usd;
                        let label = if pos.temp_range.0 == pos.temp_range.1 {
                            format!("{:.0}°", pos.temp_range.0)
                        } else {
                            format!("{:.0}-{:.0}°", pos.temp_range.0, pos.temp_range.1)
                        };

                        bucket_details.push(format!(
                            "{} {:.0}sh@${:.3} bid=${:.3} mc={:.0}% g={:.0}% edge={:+.0}% pnl=${:+.2}",
                            label, pos.shares, pos.entry_price, bid,
                            mc_prob * 100.0, gauss_prob * 100.0, (mc_prob - bid) * 100.0, pnl,
                        ));

                        bucket_infos.push(BucketInfo {
                            label, shares: pos.shares, entry: pos.entry_price,
                            bid, mc_p: mc_prob, gauss_p: gauss_prob, pnl,
                        });
                    }

                    let cluster_mc_prob = cluster_mc_prob.min(1.0);
                    let cluster_gauss_prob = cluster_gauss_prob.min(1.0);
                    let total_cost_with_sunk = total_cost + risk_state.sunk_costs.get(event_slug).copied().unwrap_or(0.0);
                    let cluster_pnl = total_bid_value - total_cost_with_sunk;
                    let pnl_pct = if total_cost_with_sunk > 0.0 { cluster_pnl / total_cost_with_sunk * 100.0 } else { 0.0 };

                    tracing::info!(
                        "MONITOR: {} | {} | d={} | mc={:.0}% g={:.0}% | cost=${:.2} bid=${:.2} pnl=${:+.2} ({:+.0}%) | HRRR={:.0}°F ({}) | [{}]",
                        first.city, event_slug, days_to_resolution,
                        cluster_mc_prob * 100.0, cluster_gauss_prob * 100.0,
                        total_cost_with_sunk, total_bid_value, cluster_pnl, pnl_pct,
                        corrected_mean, nomads_info,
                        bucket_details.join(" | "),
                    );

                    // Discord position monitor — throttle to every 30 min
                    let monitor_key = format!("discord_monitor_{}", event_slug);
                    let should_send_discord = match prev_forecasts.get(&monitor_key) {
                        None => true,
                        Some(&last_ts) => {
                            let elapsed = chrono::Utc::now().timestamp() as f64 - last_ts;
                            elapsed >= 1800.0 // 30 minutes
                        }
                    };
                    if should_send_discord {
                        prev_forecasts.insert(monitor_key, chrono::Utc::now().timestamp() as f64);
                    }
                    if should_send_discord {
                    if let Some(ref url) = get_webhook(&first.city) {
                        let discord_buckets: Vec<(String, f64, f64, f64, f64, f64, f64)> = bucket_infos.iter()
                            .map(|b| (b.label.clone(), b.shares, b.entry, b.bid, b.mc_p, b.gauss_p, b.pnl))
                            .collect();
                        discord::send_position_monitor(
                            url, &first.city, event_slug, days_to_resolution,
                            corrected_mean, &nomads_info,
                            total_cost_with_sunk, total_bid_value, cluster_pnl,
                            cluster_mc_prob, cluster_gauss_prob,
                            &discord_buckets,
                        ).await;
                    }
                    } // end should_send_discord

                    // Decision logic: BUY AND HOLD — only sell at $0.99+ (early realization)
                    // No rebalancing, no exits. Hold everything to resolution.
                    if any_at_99 {
                        // Early realization — sell the winning bucket
                        tracing::info!("EARLY REALIZATION: bucket at $0.99+");
                        for pos in positions {
                            if let Ok(Some(bid)) = clob.get_best_bid(&pos.token_id).await {
                                if bid >= 0.99 {
                                    let label = format!("{}° realization", pos.temp_range.0);
                                    if let Some((fill_bid, _)) = sell_with_retry(&clob, &pos.token_id, pos.shares, pos.neg_risk, 1000, &label).await {
                                        let pnl = fill_bid * pos.shares - pos.cost_usd;
                                        risk_state.record_resolution(&pos.market_id, pnl);
                                    }
                                }
                            }
                        }
                        risk_state.save_positions();
                        if let Some(url) = get_webhook(&first.city).or_else(|| discord_webhook.clone()) { let url = &url;
                            discord::send_cluster_exit(url, &first.city, event_slug, "Bucket at $0.99+", cluster_pnl, total_cost, total_bid_value).await;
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
                        // Check balance BEFORE redeem to detect actual payout
                        let balance_before = match clob.get_usdc_balance().await {
                            Ok(b) => b,
                            Err(_) => 0.0,
                        };

                        tracing::info!("REDEEM: Attempting redeem for {}", &condition_id[..20.min(condition_id.len())]);
                        match rlr.redeem_positions(condition_id).await {
                            Ok(()) => {
                                // Check balance AFTER redeem to determine actual payout
                                tokio::time::sleep(Duration::from_secs(3)).await;
                                let balance_after = match clob.get_usdc_balance().await {
                                    Ok(b) => b,
                                    Err(_) => balance_before,
                                };
                                let actual_payout = (balance_after - balance_before).max(0.0);

                                let pos_info = risk_state.positions.get(market_id).map(|pos| {
                                    let label = if pos.temp_range.0 == pos.temp_range.1 {
                                        format!("{:.0}°", pos.temp_range.0)
                                    } else {
                                        format!("{:.0}-{:.0}°", pos.temp_range.0, pos.temp_range.1)
                                    };
                                    (pos.event_slug.clone(), pos.cost_usd, label, pos.shares)
                                });

                                if let Some((event_slug, cost, label, shares)) = pos_info {
                                    if actual_payout > 0.1 {
                                        tracing::info!(
                                            "REDEEM: {} WON! ${:.2} payout ({:.0} shares × $1) | cost=${:.2} | pnl=${:+.2}",
                                            label, actual_payout, shares, cost, actual_payout - cost,
                                        );
                                        risk_state.record_payout(&event_slug, actual_payout, cost, &label);
                                    } else {
                                        tracing::info!(
                                            "REDEEM: {} LOST | {:.0} shares expired worthless | cost=${:.2} | pnl=${:+.2}",
                                            label, shares, cost, -cost,
                                        );
                                        risk_state.record_payout(&event_slug, 0.0, cost, &label);
                                    }
                                }
                                tracing::info!("REDEEM: Success for market {} | balance ${:.2} → ${:.2}", market_id, balance_before, balance_after);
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
                    // Check if we have a recorded payout (winner was already redeemed)
                    let resolved = risk_state.resolved_payouts.get(event_slug);
                    let has_known_payout = resolved.is_some();

                    // If we have a confirmed payout (winner redeemed), clean up immediately.
                    // Otherwise, require positions to be 12h past end_date.
                    if !has_known_payout {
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
                    }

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
                    if let Some(url) = get_webhook(&first.city).or_else(|| discord_webhook.clone()) { let url = &url;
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

                // Log METAR daily highs for all cities (for model validation)
                metar_log::log_all_cities(&http, "/opt/polymarket-weather/metar_daily.csv").await;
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

                {
                    if !risk_state.positions.is_empty() {
                        // Group by event and send cluster check for each
                        let mut clusters: std::collections::HashMap<String, Vec<OpenPosition>> = std::collections::HashMap::new();
                        for pos in risk_state.positions.values() {
                            clusters.entry(pos.event_slug.clone()).or_default().push(pos.clone());
                        }
                        for (slug, positions) in &clusters {
                            let first = &positions[0];
                            let city_cfg = match city::CITIES.iter().find(|c| c.display_name == first.city) {
                                Some(c) => c,
                                None => continue,
                            };
                            let td = first.end_date.as_deref()
                                .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok());

                            // Get ensemble forecast
                            let forecast = match weather.get_daily_high_forecasts(city_cfg, 3).await
                                .ok()
                                .and_then(|fs| td.and_then(|td| fs.into_iter().find(|f| f.target_date == td)))
                            {
                                Some(f) => f,
                                None => continue,
                            };

                            let raw_forecast_mean = forecast.mean;

                            // Compute forecast mean: raw HRRR > NBM > ensemble+bias
                            let emp_sigma_hb = td.and_then(|td_val| {
                                let key = (city_cfg.slug_name.to_string(), td_val);
                                forecast_history.get(&key).and_then(|vals| {
                                    if vals.len() >= 6 {
                                        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                                        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
                                        Some(var.sqrt().max(0.5))
                                    } else { None }
                                })
                            });
                            let (corrected_mean, prob_sigma, prob_inflation, _model_label) =
                                if city_cfg.use_hrrr {
                                    match weather.get_hrrr_forecast(city_cfg, 3).await {
                                        Ok(hrrr) => {
                                            match td.and_then(|td| hrrr.iter().find(|f| f.target_date == td)) {
                                                Some(hf) => {
                                                    (hf.high, emp_sigma_hb.unwrap_or(2.0), 1.0, "HRRR")
                                                }
                                                None => (forecast.mean + city_cfg.bias, forecast.std_dev, city_cfg.spread_inflation, "GFS+bias"),
                                            }
                                        }
                                        Err(_) => (forecast.mean + city_cfg.bias, forecast.std_dev, city_cfg.spread_inflation, "GFS+bias"),
                                    }
                                } else if city_cfg.model == city::ForecastModel::Gfs {
                                    match weather.get_nbm_forecast(city_cfg, 3).await {
                                        Ok(nbm) => {
                                            match td.and_then(|td| nbm.iter().find(|f| f.target_date == td)) {
                                                Some(nbm_f) => (nbm_f.high, forecast.std_dev, city_cfg.spread_inflation, "NBM"),
                                                None => (forecast.mean + city_cfg.bias, forecast.std_dev, city_cfg.spread_inflation, "GFS+bias"),
                                            }
                                        }
                                        Err(_) => (forecast.mean + city_cfg.bias, forecast.std_dev, city_cfg.spread_inflation, "GFS+bias"),
                                    }
                                } else {
                                    (forecast.mean + city_cfg.bias, forecast.std_dev, city_cfg.spread_inflation, match city_cfg.model {
                                        city::ForecastModel::Ecmwf => "ECMWF+bias",
                                        city::ForecastModel::Gfs => "GFS+bias",
                                    })
                                };

                            // Shift ensemble members to align with corrected center
                            let total_cost: f64 = positions.iter().map(|p| p.cost_usd).sum();
                            let mut total_bids = 0.0;
                            let mut cluster_prob = 0.0;
                            let mut expected_payout = 0.0;

                            // Use calibrated Gaussian CDF for probability
                            for pos in positions.iter() {
                                let prob = weather_signal::calibrated_bucket_probability(
                                    corrected_mean, prob_sigma, prob_inflation,
                                    pos.temp_range,
                                );
                                cluster_prob += prob;
                                expected_payout += prob * pos.shares;
                            }
                            cluster_prob = cluster_prob.min(1.0);

                            for pos in positions.iter() {
                                if let Ok(Some(bid)) = clob.get_best_bid(&pos.token_id).await {
                                    total_bids += bid * pos.shares;
                                }
                            }

                            // Edge vs current market prices (not entry prices)
                            let shares = positions[0].shares.max(1.0);
                            let market_cost_per_share = total_bids / shares;
                            let cluster_edge = cluster_prob - market_cost_per_share;

                            // Only send Discord if something meaningful changed:
                            //   - Forecast shifted >0.5°
                            //   - Probability changed >10pp
                            //   - Edge changed >5pp
                            //   - Or first report for this cluster
                            let should_notify = match last_discord.get(slug.as_str()) {
                                None => true, // First report
                                Some(prev) => {
                                    (corrected_mean - prev.forecast_mean).abs() > 0.5
                                    || (cluster_prob - prev.cluster_prob).abs() > 0.10
                                    || (cluster_edge - prev.edge).abs() > 0.05
                                }
                            };

                            if should_notify {
                                last_discord.insert(slug.clone(), LastDiscordState {
                                    forecast_mean: corrected_mean,
                                    cluster_prob,
                                    edge: cluster_edge,
                                });

                                // Discord monitoring now handled by the status timer above
                            }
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
