//! CLI tool to redeem winning positions via relayer.
//! Usage: redeem-cli <condition_id>

use alloy::signers::local::PrivateKeySigner;
use anyhow::Result;
use std::env;
use std::str::FromStr;

// Import from the crate
#[path = "simple_relayer.rs"]
mod simple_relayer;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: redeem-cli <condition_id>");
        eprintln!("  ENV_FILE=adaptive.env redeem-cli 0x1234...");
        std::process::exit(1);
    }
    let condition_id = &args[1];

    let env_file = env::var("ENV_FILE")
        .unwrap_or_else(|_| "/opt/polymarket-weather/adaptive.env".to_string());

    dotenvy::from_filename(&env_file).ok();

    let private_key = env::var("POLYMARKET_PRIVATE_KEY")
        .expect("POLYMARKET_PRIVATE_KEY required");
    let relayer_key = env::var("RELAYER_API_KEY")
        .expect("RELAYER_API_KEY required");

    let signer = PrivateKeySigner::from_str(&private_key)?;
    let relayer = simple_relayer::SimpleRelayer::new(signer, &relayer_key)?;

    eprintln!("Redeeming: {}", condition_id);
    match relayer.redeem_positions(condition_id).await {
        Ok(()) => {
            println!("OK");
            Ok(())
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    }
}
