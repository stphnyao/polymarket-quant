mod clob;
mod btc5m_postres;
mod coinbase_feed;
mod config;
mod simple_relayer;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_target(false)
        .with_ansi(false)
        .init();

    dotenvy::from_path("/opt/polymarket-weather/postres5m.env").ok();
    dotenvy::from_path("/opt/polymarket-weather/btc5m.env").ok();
    dotenvy::from_path("/opt/polymarket-weather/.env").ok();

    let api_key = std::env::var("POLYMARKET_API_KEY").expect("POLYMARKET_API_KEY required");
    let api_secret = std::env::var("POLYMARKET_API_SECRET").expect("POLYMARKET_API_SECRET required");
    let passphrase = std::env::var("POLYMARKET_PASSPHRASE").expect("POLYMARKET_PASSPHRASE required");
    let private_key = std::env::var("POLYMARKET_PRIVATE_KEY").expect("POLYMARKET_PRIVATE_KEY required");
    let funder_str = std::env::var("POLYMARKET_FUNDER").unwrap_or_default();

    let signer = alloy::signers::local::PrivateKeySigner::from_bytes(
        &private_key.parse::<alloy::primitives::B256>().expect("Invalid private key"),
    ).expect("Invalid signer");

    let funder: alloy::primitives::Address = if funder_str.is_empty() {
        signer.address()
    } else {
        funder_str.parse().expect("Invalid POLYMARKET_FUNDER")
    };

    let dry_run = std::env::var("POSTRES5M_DRY_RUN")
        .map(|v| v != "false" && v != "0")
        .unwrap_or(true);

    let clob = clob::ClobClient::new(
        &api_key,
        &api_secret,
        &passphrase,
        signer,
        funder,
        false,
    );

    // Start Coinbase L2 feed
    let coinbase_state = coinbase_feed::new_shared_state();
    let _coinbase_task = coinbase_feed::spawn_coinbase_feed(coinbase_state.clone());

    tracing::info!("BTC 5m Post-Resolution Bot v2 starting (dry_run={})", dry_run);

    // Wait for Coinbase feed to become healthy
    tracing::info!("Waiting for Coinbase feed...");
    loop {
        let state = { coinbase_state.read().await.feed_state };
        if state == coinbase_feed::FeedState::Healthy {
            let mid = coinbase_state.read().await.mid_price.unwrap_or(0.0);
            tracing::info!("Coinbase feed healthy (mid=${:.2})", mid);
            break;
        }
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }

    btc5m_postres::run_postres5m_bot(&clob, coinbase_state, dry_run).await;
}
