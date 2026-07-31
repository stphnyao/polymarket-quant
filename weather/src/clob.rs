use alloy::primitives::{Address, U256};
use alloy::signers::local::PrivateKeySigner;
use alloy::signers::Signer;
use alloy::sol;
use alloy::sol_types::{Eip712Domain, SolStruct};
use anyhow::{Context, Result, bail};
use base64::Engine;
use hmac::{Hmac, Mac};
use reqwest::header::{HeaderMap, HeaderValue};
use sha2::Sha256;
use std::time::{SystemTime, UNIX_EPOCH};

const CLOB_BASE: &str = "https://clob.polymarket.com";
const EXCHANGE_ADDRESS: &str = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E";
const NEG_RISK_EXCHANGE_ADDRESS: &str = "0xC5d563A36AE78145C45a50134d48A1215220f80a";
const CHAIN_ID: u64 = 137;

// EIP-712 typed struct for order signing
// IMPORTANT: Struct name MUST be "Order" to match Polymarket's EIP-712 type hash
sol! {
    #[derive(Debug)]
    struct Order {
        uint256 salt;
        address maker;
        address signer;
        address taker;
        uint256 tokenId;
        uint256 makerAmount;
        uint256 takerAmount;
        uint256 expiration;
        uint256 nonce;
        uint256 feeRateBps;
        uint8 side;
        uint8 signatureType;
    }
}

#[derive(Debug, Clone, Copy)]
pub enum OrderSide {
    Buy,
    Sell,
}

#[derive(Debug, Clone, Copy)]
pub enum OrderType {
    /// Fill-or-Kill (all or nothing)
    Fok,
    /// Good-til-Cancelled
    Gtc,
    /// Fill-and-Kill (partial fills OK, cancel remainder)
    Fak,
}

impl std::fmt::Display for OrderType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrderType::Fok => write!(f, "FOK"),
            OrderType::Gtc => write!(f, "GTC"),
            OrderType::Fak => write!(f, "FAK"),
        }
    }
}

#[derive(Debug)]
pub struct OrderResponse {
    pub order_id: String,
    pub status: String,
    /// Actual shares filled (from taker_amount_filled or size_matched).
    /// 0.0 if not available in response.
    pub shares_filled: f64,
    /// For sells: actual USDC received (from takingAmount, in dollars).
    /// For buys: 0.0 (not used — takingAmount is pre-fee tokens).
    pub taking_amount_usd: f64,
}

pub struct ClobClient {
    http: reqwest::Client,
    api_key: String,
    api_secret: String,
    passphrase: String,
    signer: PrivateKeySigner,
    funder: Address,
    dry_run: bool,
}

impl ClobClient {
    pub fn new(
        api_key: &str,
        api_secret: &str,
        passphrase: &str,
        signer: PrivateKeySigner,
        funder: Address,
        dry_run: bool,
    ) -> Self {
        Self {
            http: reqwest::Client::new(),
            api_key: api_key.to_string(),
            api_secret: api_secret.to_string(),
            passphrase: passphrase.to_string(),
            signer,
            funder,
            dry_run,
        }
    }

    pub fn signer(&self) -> &PrivateKeySigner {
        &self.signer
    }

    /// Build HMAC-SHA256 L2 auth headers for CLOB API.
    fn l2_headers(&self, method: &str, path: &str, body: &str) -> Result<HeaderMap> {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .to_string();

        let message = format!("{}{}{}{}", timestamp, method, path, body);

        // Polymarket API secret uses URL-safe base64 (contains - and _ chars)
        let hmac_key = base64::engine::general_purpose::URL_SAFE
            .decode(&self.api_secret)
            .or_else(|_| base64::engine::general_purpose::STANDARD.decode(&self.api_secret))
            .context("Failed to decode API secret")?;

        let mut mac = Hmac::<Sha256>::new_from_slice(&hmac_key)
            .map_err(|e| anyhow::anyhow!("HMAC key error: {e}"))?;
        mac.update(message.as_bytes());
        let signature = base64::engine::general_purpose::URL_SAFE
            .encode(mac.finalize().into_bytes());

        let mut headers = HeaderMap::new();
        // Header names use UNDERSCORES (matching py-clob-client), address is signer (checksummed)
        let signer_addr = self.signer.address();
        headers.insert("POLY_ADDRESS", HeaderValue::from_str(&format!("{}", signer_addr))?);
        headers.insert("POLY_SIGNATURE", HeaderValue::from_str(&signature)?);
        headers.insert("POLY_TIMESTAMP", HeaderValue::from_str(&timestamp)?);
        headers.insert("POLY_API_KEY", HeaderValue::from_str(&self.api_key)?);
        headers.insert("POLY_PASSPHRASE", HeaderValue::from_str(&self.passphrase)?);

        Ok(headers)
    }

    /// EIP-712 domain for order signing.
    fn eip712_domain(&self, neg_risk: bool) -> Eip712Domain {
        let exchange: Address = if neg_risk {
            NEG_RISK_EXCHANGE_ADDRESS.parse().unwrap()
        } else {
            EXCHANGE_ADDRESS.parse().unwrap()
        };

        Eip712Domain {
            name: Some("Polymarket CTF Exchange".into()),
            version: Some("1".into()),
            chain_id: Some(U256::from(CHAIN_ID)),
            verifying_contract: Some(exchange),
            salt: None,
        }
    }

    /// Place an order on the CLOB.
    ///
    /// Returns order_id and status.
    pub async fn place_order(
        &self,
        token_id: &str,
        price: f64,
        size: f64,
        side: OrderSide,
        order_type: OrderType,
        neg_risk: bool,
        fee_rate_bps: u32,
    ) -> Result<OrderResponse> {
        self.place_order_opts(token_id, price, size, side, order_type, neg_risk, fee_rate_bps, false).await
    }

    /// Place an order with additional options (post_only flag).
    pub async fn place_order_opts(
        &self,
        token_id: &str,
        price: f64,
        size: f64,
        side: OrderSide,
        order_type: OrderType,
        neg_risk: bool,
        fee_rate_bps: u32,
        post_only: bool,
    ) -> Result<OrderResponse> {
        let side_str = match side {
            OrderSide::Buy => "BUY",
            OrderSide::Sell => "SELL",
        };

        if self.dry_run {
            tracing::info!(
                "DRY RUN: {} {:.2} tokens @ ${:.3} ({}) [{}]",
                side_str, size, price, order_type, token_id,
            );
            let fake_id = format!("dry-{:016x}", rand::random::<u64>());
            return Ok(OrderResponse {
                order_id: fake_id,
                status: "matched".to_string(),
                shares_filled: size,
                taking_amount_usd: price * size,
            });
        }

        let signer_address = self.signer.address();

        // CRITICAL: Round price to $0.01 ticks FIRST, then compute amounts.
        // py-clob-client does: raw_price = round(price, 2)
        // Off-tick prices (e.g. $0.3525) cause "no orders found to match" errors.
        let tick_price = (price * 100.0).round() / 100.0;

        // Calculate amounts in micro-units (6 decimals)
        // CLOB requires: USDC amounts rounded to 2dp (multiples of 10000),
        // token amounts rounded to 4dp (multiples of 100)
        let (maker_amount, taker_amount) = match side {
            OrderSide::Buy => {
                // maker=USDC (2dp from tick_price * size), taker=tokens (4dp)
                let usdc = ((tick_price * size * 100.0).round() as u128) * 10_000;
                let tokens = ((size * 10_000.0).round() as u128) * 100;
                (usdc, tokens)
            }
            OrderSide::Sell => {
                // maker=tokens (4dp), taker=USDC (4dp)
                let tokens = ((size * 10_000.0).round() as u128) * 100;
                let usdc = ((tick_price * size * 10_000.0).round() as u128) * 100;
                (tokens, usdc)
            }
        };

        tracing::debug!(
            "CLOB AMOUNTS: tick_price={:.2} size={:.2} maker={} taker={} eff_price={:.4}",
            tick_price, size, maker_amount, taker_amount,
            maker_amount as f64 / taker_amount as f64,
        );

        let side_int: u8 = match side {
            OrderSide::Buy => 0,
            OrderSide::Sell => 1,
        };

        // Salt: timestamp * random (matching py-clob-client range ~0-2B)
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let salt_val: u64 = ((now_secs as f64) * rand::random::<f64>()) as u64;
        let salt = U256::from(salt_val);
        let token_id_u256 = U256::from_str_radix(token_id, 10)
            .context("Invalid token ID (expected decimal string)")?;

        // signatureType=1 for proxy wallets (POLY_PROXY), 0 for EOA
        let sig_type: u8 = 1;

        let order = Order {
            salt,
            maker: self.funder,
            signer: signer_address,
            taker: Address::ZERO,
            tokenId: token_id_u256,
            makerAmount: U256::from(maker_amount),
            takerAmount: U256::from(taker_amount),
            expiration: U256::ZERO,
            nonce: U256::ZERO,
            feeRateBps: U256::from(fee_rate_bps),
            side: side_int,
            signatureType: sig_type,
        };

        // EIP-712 signing
        let domain = self.eip712_domain(neg_risk);
        let signing_hash = order.eip712_signing_hash(&domain);
        let signature = self.signer.sign_hash(&signing_hash).await
            .map_err(|e| anyhow::anyhow!("EIP-712 signing failed: {e}"))?;
        let sig_hex = format!("0x{}", hex::encode(signature.as_bytes()));

        // Build API payload (matching py-clob-client format exactly)
        let payload = serde_json::json!({
            "order": {
                "salt": salt_val,
                "maker": format!("{}", self.funder),
                "signer": format!("{}", signer_address),
                "taker": format!("{}", Address::ZERO),
                "tokenId": token_id,
                "makerAmount": maker_amount.to_string(),
                "takerAmount": taker_amount.to_string(),
                "expiration": "0",
                "nonce": "0",
                "feeRateBps": fee_rate_bps.to_string(),
                "side": side_str,
                "signatureType": sig_type,
                "signature": sig_hex,
            },
            "owner": &self.api_key,
            "orderType": order_type.to_string(),
            "postOnly": post_only,
        });

        let body = serde_json::to_string(&payload)?;
        let headers = self.l2_headers("POST", "/order", &body)?;

        tracing::info!(
            "CLOB: {} {:.2} tokens @ ${:.3} ({}) [{}]",
            side_str, size, price, order_type,
            &token_id[..20.min(token_id.len())],
        );
        tracing::debug!("CLOB BODY: {}", body);

        let resp = self.http
            .post(format!("{}/order", CLOB_BASE))
            .headers(headers)
            .header("Content-Type", "application/json")
            .body(body)
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
            .context("CLOB order request failed")?;

        let status_code = resp.status();
        let text = resp.text().await.context("Failed to read CLOB response")?;

        if !status_code.is_success() {
            bail!("CLOB order failed ({}): {}", status_code, text);
        }

        let v: serde_json::Value = serde_json::from_str(&text)
            .context("Failed to parse CLOB response")?;

        tracing::debug!("CLOB RESP: {}", text);

        let order_id = v.get("orderID")
            .or_else(|| v.get("order_id"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let resp_status = v.get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        // Extract actual filled size from response.
        // NOTE: For buys, "takingAmount" is PRE-FEE tokens (not what lands in wallet).
        // We do NOT use takingAmount for sell sizing — the fee model is more accurate.
        // "size_matched" from get_order is used for sell fill detection.
        let shares_filled = v.get("size_matched")
            .or_else(|| v.get("sizeMatched"))
            .and_then(|v| v.as_str().and_then(|s| s.parse::<f64>().ok())
                .or_else(|| v.as_f64()))
            .unwrap_or(0.0);

        // For sells: takingAmount = actual USDC received (in micro-units, divide by 1e6).
        // This captures price improvement when our ask is below the best bid.
        let taking_amount_raw = v.get("takingAmount")
            .and_then(|v| v.as_str().and_then(|s| s.parse::<f64>().ok())
                .or_else(|| v.as_f64()))
            .unwrap_or(0.0);
        let taking_amount_usd = if taking_amount_raw > 1000.0 {
            taking_amount_raw / 1e6 // micro-units → dollars
        } else {
            taking_amount_raw // already in dollars
        };

        tracing::info!(
            "CLOB: Order {} — status={} filled={:.2} taking=${:.3}",
            &order_id[..16.min(order_id.len())],
            resp_status,
            shares_filled,
            taking_amount_usd,
        );

        Ok(OrderResponse {
            order_id,
            status: resp_status,
            shares_filled,
            taking_amount_usd,
        })
    }

    /// Cancel an order by ID.
    pub async fn cancel_order(&self, order_id: &str) -> Result<()> {
        if self.dry_run {
            tracing::info!("DRY RUN: Cancel order {}", order_id);
            return Ok(());
        }

        let body = serde_json::json!({ "orderID": order_id }).to_string();
        let headers = self.l2_headers("DELETE", "/order", &body)?;

        let resp = self.http
            .delete(format!("{}/order", CLOB_BASE))
            .headers(headers)
            .header("Content-Type", "application/json")
            .body(body)
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .context("CLOB cancel request failed")?;

        if !resp.status().is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("CLOB cancel failed: {}", text);
        }

        tracing::info!("CLOB: Cancelled order {}", order_id);
        Ok(())
    }

    /// Get order status.
    pub async fn get_order(&self, order_id: &str) -> Result<serde_json::Value> {
        if self.dry_run {
            return Ok(serde_json::json!({ "status": "matched" }));
        }

        let path = format!("/data/order/{}", order_id);
        let headers = self.l2_headers("GET", &path, "")?;

        let resp = self.http
            .get(format!("{}{}", CLOB_BASE, path))
            .headers(headers)
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .context("CLOB get order failed")?;

        let text = resp.text().await?;
        serde_json::from_str(&text).context("Failed to parse order response")
    }

    /// Get balance and allowance for a token.
    pub async fn get_balance_allowance(&self, token_id: &str) -> Result<(f64, f64)> {
        if self.dry_run {
            return Ok((100.0, 100.0));
        }

        // GET request: HMAC signs empty body, params go in query string
        let headers = self.l2_headers("GET", "/balance-allowance", "")?;

        let resp = self.http
            .get(format!("{}/balance-allowance", CLOB_BASE))
            .headers(headers)
            .query(&[("asset_type", "CONDITIONAL"), ("token_id", token_id), ("signature_type", "1")])
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .context("CLOB balance request failed")?;

        let text = resp.text().await?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .context("Failed to parse balance response")?;

        // Parse balance — API returns as string in micro-units (6 decimals)
        // e.g. "200000" = 0.2 tokens, same as USDC
        let raw_balance: f64 = v.get("balance")
            .and_then(|v| v.as_str().and_then(|s| s.parse().ok())
                .or_else(|| v.as_f64()))
            .unwrap_or(0.0);
        let raw_allowance: f64 = v.get("allowance")
            .and_then(|v| v.as_str().and_then(|s| s.parse().ok())
                .or_else(|| v.as_f64()))
            .unwrap_or(0.0);

        // Convert from micro-units if value looks like micro-units (> 100)
        let balance = if raw_balance > 100.0 { raw_balance / 1e6 } else { raw_balance };
        let allowance = if raw_allowance > 100.0 { raw_allowance / 1e6 } else { raw_allowance };

        if balance > 0.0 {
            tracing::info!("CLOB: Token balance={:.4} (raw={}) allowance={:.4}", balance, raw_balance, allowance);
        }

        Ok((balance, allowance))
    }

    /// Get USDC (collateral) balance.
    pub async fn get_usdc_balance(&self) -> Result<f64> {
        if self.dry_run {
            return Ok(100.0);
        }

        let headers = self.l2_headers("GET", "/balance-allowance", "")?;
        let resp = self.http
            .get(format!("{}/balance-allowance", CLOB_BASE))
            .headers(headers)
            .query(&[("asset_type", "COLLATERAL"), ("signature_type", "1")])
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .context("CLOB USDC balance request failed")?;

        let text = resp.text().await?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .context("Failed to parse USDC balance response")?;

        let balance: f64 = v.get("balance")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);

        Ok(balance / 1e6) // Convert from micro-units
    }

    /// Get the best bid price for a token from the CLOB order book.
    /// Returns None if no bids exist.
    pub async fn get_best_bid(&self, token_id: &str) -> Result<Option<f64>> {
        if self.dry_run {
            return Ok(Some(0.50));
        }

        let resp = self.http
            .get(format!("{}/book", CLOB_BASE))
            .query(&[("token_id", token_id)])
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .context("CLOB book request failed")?;

        let text = resp.text().await?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .context("Failed to parse book response")?;

        // Book response has "bids" array, each with "price" field
        let best_bid = v.get("bids")
            .and_then(|b| b.as_array())
            .and_then(|bids| {
                bids.iter()
                    .filter_map(|b| {
                        b.get("price")
                            .and_then(|p| p.as_str().and_then(|s| s.parse::<f64>().ok())
                                .or_else(|| p.as_f64()))
                    })
                    .fold(None, |max: Option<f64>, p| {
                        Some(max.map_or(p, |m: f64| m.max(p)))
                    })
            });

        Ok(best_bid)
    }

    /// Get the best ask price and depth for a token.
    /// Returns (best_ask, depth_within_5c) or None if no asks.
    pub async fn get_ask_book(&self, token_id: &str) -> Result<Option<(f64, f64)>> {
        if self.dry_run {
            return Ok(Some((0.50, 100.0)));
        }

        let resp = self.http
            .get(format!("{}/book", CLOB_BASE))
            .query(&[("token_id", token_id)])
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .context("CLOB book request failed")?;

        let text = resp.text().await?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .context("Failed to parse book response")?;

        let asks = match v.get("asks").and_then(|a| a.as_array()) {
            Some(a) => a,
            None => return Ok(None),
        };

        if asks.is_empty() {
            return Ok(None);
        }

        // Find best (lowest) ask
        let mut best_ask = f64::INFINITY;
        for ask in asks {
            if let Some(price) = ask.get("price")
                .and_then(|p| p.as_str().and_then(|s| s.parse::<f64>().ok()).or_else(|| p.as_f64()))
            {
                if price < best_ask {
                    best_ask = price;
                }
            }
        }

        if best_ask == f64::INFINITY {
            return Ok(None);
        }

        // Calculate depth within 5c of best ask
        let mut depth = 0.0;
        for ask in asks {
            let price = ask.get("price")
                .and_then(|p| p.as_str().and_then(|s| s.parse::<f64>().ok()).or_else(|| p.as_f64()))
                .unwrap_or(f64::INFINITY);
            let size = ask.get("size")
                .and_then(|s| s.as_str().and_then(|s| s.parse::<f64>().ok()).or_else(|| s.as_f64()))
                .unwrap_or(0.0);

            if price <= best_ask + 0.05 {
                depth += size;
            }
        }

        Ok(Some((best_ask, depth)))
    }

    /// Tell the CLOB indexer to refresh balance/allowance for a token.
    /// This is gasless (no MATIC needed) — it just pokes the indexer to re-read on-chain state.
    pub async fn update_balance_allowance(&self, token_id: &str) -> Result<()> {
        if self.dry_run {
            return Ok(());
        }

        let headers = self.l2_headers("GET", "/balance-allowance/update", "")?;

        let resp = self.http
            .get(format!("{}/balance-allowance/update", CLOB_BASE))
            .headers(headers)
            .query(&[
                ("asset_type", "CONDITIONAL"),
                ("token_id", token_id),
                ("signature_type", "1"), // POLY_PROXY
            ])
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .context("CLOB update balance request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("Update balance failed ({}): {}", status, text);
        }

        tracing::info!("CLOB: Balance/allowance update triggered for token");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_amounts_buy() {
        // Buy 10 tokens at $0.52
        let price: f64 = 0.52;
        let size: f64 = 10.0;
        let usdc = (price * size * 1_000_000.0).round() as u128;
        let tokens = (size * 1_000_000.0).round() as u128;
        assert_eq!(usdc, 5_200_000);
        assert_eq!(tokens, 10_000_000);
    }

    #[test]
    fn order_amounts_sell() {
        // Sell 10 tokens at $0.55
        let price: f64 = 0.55;
        let size: f64 = 10.0;
        let tokens = (size * 1_000_000.0).round() as u128;
        let usdc = (price * size * 1_000_000.0).round() as u128;
        assert_eq!(tokens, 10_000_000);
        assert_eq!(usdc, 5_500_000);
    }

    #[test]
    fn eip712_domain_regular() {
        let signer: PrivateKeySigner = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
            .parse().unwrap();
        let client = ClobClient::new("key", "c2VjcmV0", "pass", signer, Address::ZERO, true);
        let domain = client.eip712_domain(false);
        assert_eq!(domain.verifying_contract.unwrap(), EXCHANGE_ADDRESS.parse::<Address>().unwrap());
    }

    #[test]
    fn eip712_domain_neg_risk() {
        let signer: PrivateKeySigner = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
            .parse().unwrap();
        let client = ClobClient::new("key", "c2VjcmV0", "pass", signer, Address::ZERO, true);
        let domain = client.eip712_domain(true);
        assert_eq!(domain.verifying_contract.unwrap(), NEG_RISK_EXCHANGE_ADDRESS.parse::<Address>().unwrap());
    }

    #[test]
    fn eip712_signing_hash_matches_python() {
        // Compare our EIP-712 signing hash with Python's for the same inputs
        // Parity check against the Python implementation. The expected hash
        // below was computed for one specific signer address, so this test
        // needs the matching key supplied out of band:
        //     POLYMARKET_TEST_PRIVATE_KEY=0x... cargo test
        // Skipped when unset so the suite passes without secrets in the repo.
        let Ok(test_key) = std::env::var("POLYMARKET_TEST_PRIVATE_KEY") else {
            eprintln!("skipping: POLYMARKET_TEST_PRIVATE_KEY not set");
            return;
        };
        let signer: PrivateKeySigner = test_key.parse().unwrap();
        let funder: Address = std::env::var("POLYMARKET_TEST_FUNDER")
            .unwrap_or_else(|_| "0x0000000000000000000000000000000000000000".into())
            .parse().unwrap();
        let client = ClobClient::new("key", "c2VjcmV0", "pass", signer, funder, true);

        let order = Order {
            salt: U256::from(78228190u64),
            maker: funder,
            signer: client.signer.address(),
            taker: Address::ZERO,
            tokenId: U256::from_str_radix("2511819663767877535595834016758463678069560628952116399314496264542516963236", 10).unwrap(),
            makerAmount: U256::from(1920000u64),
            takerAmount: U256::from(6000000u64),
            expiration: U256::ZERO,
            nonce: U256::ZERO,
            feeRateBps: U256::from(1000u64),
            side: 0, // BUY
            signatureType: 1, // POLY_PROXY
        };

        let domain = client.eip712_domain(false);
        let signing_hash = order.eip712_signing_hash(&domain);
        let hash_hex = format!("0x{}", hex::encode(signing_hash.as_slice()));

        // Python computed: 0x5a7b9c37f72e229cdf5f48f9dc10412289742dd46491e46e0479b993b40a2c11
        eprintln!("Rust signing hash: {}", hash_hex);
        assert_eq!(
            hash_hex,
            "0x5a7b9c37f72e229cdf5f48f9dc10412289742dd46491e46e0479b993b40a2c11",
            "EIP-712 signing hash should match Python implementation"
        );
    }
}
