use anyhow::{Context, Result};
use alloy::primitives::Address;
use alloy::providers::{Provider, ProviderBuilder};
use alloy::signers::local::PrivateKeySigner;
use alloy::sol;
use alloy::sol_types::SolCall;
use alloy::rpc::types::TransactionRequest;
use std::str::FromStr;

// Contract addresses on Polygon
const CTF_ADDRESS: &str = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045";
const EXCHANGE_ADDRESS: &str = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E";
const NEG_RISK_EXCHANGE_ADDRESS: &str = "0xC5d563A36AE78145C45a50134d48A1215220f80a";
const DEFAULT_RPC: &str = "https://polygon-rpc.com";

// CTF ERC-1155 interface for setApprovalForAll
sol! {
    #[derive(Debug)]
    interface ICTF {
        function setApprovalForAll(address operator, bool approved) external;
        function isApprovedForAll(address owner, address operator) external view returns (bool);
        function balanceOf(address owner, uint256 id) external view returns (uint256);
    }
}

/// Emit setApprovalForAll(exchange, true) on-chain to warm the CLOB indexer.
///
/// This forces the CLOB's allowance cache to refresh. The indexer has a known bug
/// where it shows allowance=0 for new token IDs in rotating 15-min markets.
///
/// After calling this, wait ~15 seconds for the indexer to process the event.
pub async fn warm_approval(
    signer: &PrivateKeySigner,
    rpc_url: Option<&str>,
) -> Result<()> {
    let rpc = rpc_url.unwrap_or(DEFAULT_RPC);

    let provider = ProviderBuilder::new()
        .wallet(signer.clone())
        .connect(rpc)
        .await?;

    let ctf_addr: Address = CTF_ADDRESS.parse().context("Invalid CTF address")?;
    let exchange_addr: Address = EXCHANGE_ADDRESS.parse().context("Invalid exchange address")?;
    let neg_risk_addr: Address = NEG_RISK_EXCHANGE_ADDRESS.parse().context("Invalid neg risk address")?;

    // Approve both exchanges
    for (name, operator) in [("CTF Exchange", exchange_addr), ("NegRisk Exchange", neg_risk_addr)] {
        let calldata = ICTF::setApprovalForAllCall {
            operator,
            approved: true,
        }
        .abi_encode();

        let tx = TransactionRequest::default()
            .to(ctf_addr)
            .input(calldata.into());

        match provider.send_transaction(tx).await {
            Ok(pending) => {
                let receipt = pending.get_receipt().await?;
                tracing::info!(
                    "APPROVAL: setApprovalForAll({name}) | tx={:?} | status={:?}",
                    receipt.transaction_hash,
                    receipt.status(),
                );
            }
            Err(e) => {
                tracing::error!("APPROVAL: Failed for {name}: {e}");
            }
        }
    }

    Ok(())
}

