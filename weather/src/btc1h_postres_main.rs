mod clob;
mod btc1h_postres;
mod config;
mod simple_relayer;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_target(false)
        .with_ansi(false)
        .init();

    dotenvy::from_path("/opt/polymarket-weather/postres.env").ok();
    dotenvy::from_path("/opt/polymarket-weather/penny.env").ok();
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

    let dry_run = std::env::var("POSTRES_DRY_RUN")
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

    tracing::info!("BTC 1H Post-Resolution Bot starting (dry_run={})", dry_run);

    btc1h_postres::run_postres_bot(&clob, dry_run).await;
}
