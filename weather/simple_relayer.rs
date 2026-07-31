//! Simple Relayer client using Relayer API Key auth.
//!
//! Uses the straightforward `RELAYER_API_KEY` + `RELAYER_API_KEY_ADDRESS` headers
//! instead of the complex Builder HMAC signing flow.

use alloy::primitives::{Address, FixedBytes, U256, keccak256};
use alloy::signers::local::PrivateKeySigner;
use alloy::signers::Signer;
use alloy::sol;
use alloy::sol_types::SolCall;
use anyhow::{Context, Result, bail};

const RELAYER_URL: &str = "https://relayer-v2.polymarket.com";
const PROXY_FACTORY: &str = "0xaB45c5A4B0c941a2F231C04C3f49182e1A254052";
const PROXY_INIT_CODE_HASH: &str = "0xd21df8dc65880a8606f09fe0ce3df9b8869287ab0b058be05aa9e8af6330a00b";
const CTF_ADDRESS: &str = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045";
const USDC_ADDRESS: &str = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174";

sol! {
    interface ICTF {
        function redeemPositions(
            address collateralToken,
            bytes32 parentCollectionId,
            bytes32 conditionId,
            uint256[] indexSets
        ) external;
    }
}

pub struct SimpleRelayer {
    http: reqwest::Client,
    signer: PrivateKeySigner,
    api_key: String,
    signer_address: String,
    proxy_address: Address,
}

impl SimpleRelayer {
    pub fn new(
        signer: PrivateKeySigner,
        api_key: &str,
    ) -> Result<Self> {
        let signer_address = format!("{:?}", signer.address());
        let proxy_address = derive_proxy_address(signer.address())?;
        tracing::info!(
            "SIMPLE_RELAYER: signer={} proxy={:?}",
            signer_address, proxy_address,
        );

        Ok(Self {
            http: reqwest::Client::new(),
            signer,
            api_key: api_key.to_string(),
            signer_address,
            proxy_address,
        })
    }

    /// Get nonce + relay address from the relayer.
    async fn get_relay_payload(&self) -> Result<(String, String)> {
        let url = format!(
            "{}/relay-payload?address={}&type=PROXY",
            RELAYER_URL, self.signer_address,
        );

        let resp = self.http
            .get(&url)
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
            .context("Relayer relay-payload request failed")?;

        let v: serde_json::Value = resp.json().await
            .context("Failed to parse relay-payload")?;

        let relay_address = v.get("address")
            .and_then(|n| n.as_str())
            .context("No address in relay-payload")?
            .to_string();
        let nonce = v.get("nonce")
            .and_then(|n| n.as_str().map(|s| s.to_string())
                .or_else(|| n.as_u64().map(|n| n.to_string())))
            .context("No nonce in relay-payload")?;

        Ok((relay_address, nonce))
    }

    /// Encode proxy(calls) calldata.
    fn encode_proxy_calldata(&self, to: Address, calldata: Vec<u8>) -> Vec<u8> {
        use alloy::dyn_abi::DynSolValue;

        let selector = &keccak256(b"proxy((uint8,address,uint256,bytes)[])")[..4];

        let call = DynSolValue::Tuple(vec![
            DynSolValue::Uint(U256::from(1u8), 8), // CALL
            DynSolValue::Address(to),
            DynSolValue::Uint(U256::ZERO, 256),
            DynSolValue::Bytes(calldata),
        ]);

        let args = DynSolValue::Array(vec![call]);
        let encoded_args = args.abi_encode_params();

        let mut result = Vec::with_capacity(4 + encoded_args.len());
        result.extend_from_slice(selector);
        result.extend_from_slice(&encoded_args);
        result
    }

    /// Build struct hash for signing (same as old relayer).
    fn build_struct_hash(
        &self,
        from_addr: &str,
        to_addr: &str,
        data: &[u8],
        nonce: &str,
        relay_addr: &str,
    ) -> Vec<u8> {
        let relay_hub = "0xD216153c06E857cD7f72665E0aF1d7D82172F494";
        let mut buf = Vec::new();
        buf.extend_from_slice(b"rlx:");
        buf.extend_from_slice(&hex_to_bytes(from_addr));
        buf.extend_from_slice(&hex_to_bytes(to_addr));
        buf.extend_from_slice(data);
        buf.extend_from_slice(&[0u8; 32]); // tx_fee
        buf.extend_from_slice(&[0u8; 32]); // gasPrice
        buf.extend_from_slice(&str_to_bytes32("500000")); // gasLimit
        buf.extend_from_slice(&str_to_bytes32(nonce));
        buf.extend_from_slice(&hex_to_bytes(relay_hub));
        buf.extend_from_slice(&hex_to_bytes(relay_addr));
        keccak256(&buf).to_vec()
    }

    /// Sign with personal_sign.
    async fn sign_hash(&self, hash: &[u8]) -> Result<String> {
        let sig = self.signer.sign_message(hash).await
            .context("Failed to sign")?;
        let mut sig_bytes = [0u8; 65];
        sig_bytes[..32].copy_from_slice(&sig.r().to_be_bytes::<32>());
        sig_bytes[32..64].copy_from_slice(&sig.s().to_be_bytes::<32>());
        sig_bytes[64] = if sig.v() { 0x1c } else { 0x1b };
        Ok(format!("0x{}", hex::encode(sig_bytes)))
    }

    /// Submit a transaction using the simple Relayer API Key auth.
    async fn submit(&self, to: Address, calldata: Vec<u8>) -> Result<String> {
        let factory_hex = format!("{:?}", PROXY_FACTORY.parse::<Address>()?);
        let proxy_hex = format!("{:?}", self.proxy_address);

        let (relay_address, nonce) = self.get_relay_payload().await?;

        let proxy_data = self.encode_proxy_calldata(to, calldata);
        let proxy_data_hex = format!("0x{}", hex::encode(&proxy_data));

        let struct_hash = self.build_struct_hash(
            &self.signer_address,
            &factory_hex,
            &proxy_data,
            &nonce,
            &relay_address,
        );

        let signature = self.sign_hash(&struct_hash).await?;

        let payload = serde_json::json!({
            "from": self.signer_address,
            "to": factory_hex,
            "proxyWallet": proxy_hex,
            "data": proxy_data_hex,
            "nonce": nonce,
            "signature": signature,
            "signatureParams": {
                "gasPrice": "0",
                "gasLimit": "500000",
                "relayerFee": "0",
                "relayHub": "0xD216153c06E857cD7f72665E0aF1d7D82172F494",
                "relay": relay_address,
            },
            "type": "PROXY",
            "metadata": "redeem",
        });

        let resp = self.http
            .post(format!("{}/submit", RELAYER_URL))
            .header("RELAYER_API_KEY", &self.api_key)
            .header("RELAYER_API_KEY_ADDRESS", &self.signer_address)
            .header("Content-Type", "application/json")
            .json(&payload)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .await
            .context("Relayer submit failed")?;

        let status = resp.status();
        let text = resp.text().await?;

        if !status.is_success() {
            bail!("Relayer returned {}: {}", status, text);
        }

        let result: serde_json::Value = serde_json::from_str(&text)?;
        let tx_id = result.get("transactionID")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        tracing::info!("RELAYER: Submitted tx={}", tx_id);
        Ok(tx_id)
    }

    /// Redeem winning tokens after market resolution.
    pub async fn redeem_positions(&self, condition_id: &str) -> Result<()> {
        let ctf_addr: Address = CTF_ADDRESS.parse()?;
        let usdc_addr: Address = USDC_ADDRESS.parse()?;

        let cid_hex = if condition_id.starts_with("0x") {
            condition_id.to_string()
        } else {
            format!("0x{}", condition_id)
        };
        let cid_bytes: FixedBytes<32> = cid_hex.parse()
            .context(format!("Invalid condition_id: {}", cid_hex))?;

        let calldata = ICTF::redeemPositionsCall {
            collateralToken: usdc_addr,
            parentCollectionId: FixedBytes::ZERO,
            conditionId: cid_bytes,
            indexSets: vec![U256::from(1u64), U256::from(2u64)],
        };

        tracing::info!(
            "RELAYER: Redeeming {}...",
            &condition_id[..20.min(condition_id.len())],
        );

        let tx_id = self.submit(ctf_addr, calldata.abi_encode()).await?;
        tracing::info!("RELAYER: Redeem submitted tx={}", tx_id);
        Ok(())
    }
}

fn derive_proxy_address(signer: Address) -> Result<Address> {
    let factory: Address = PROXY_FACTORY.parse()?;
    let init_code_hash: FixedBytes<32> = PROXY_INIT_CODE_HASH.parse()?;
    let salt = keccak256(signer.as_slice());
    let mut input = Vec::with_capacity(85);
    input.push(0xff);
    input.extend_from_slice(factory.as_slice());
    input.extend_from_slice(salt.as_slice());
    input.extend_from_slice(init_code_hash.as_slice());
    let hash = keccak256(&input);
    Ok(Address::from_slice(&hash[12..]))
}

fn hex_to_bytes(s: &str) -> Vec<u8> {
    let s = s.strip_prefix("0x").unwrap_or(s);
    hex::decode(s).unwrap_or_default()
}

fn str_to_bytes32(s: &str) -> [u8; 32] {
    let n: u64 = s.parse().unwrap_or(0);
    let mut buf = [0u8; 32];
    buf[24..].copy_from_slice(&n.to_be_bytes());
    buf
}
