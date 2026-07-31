use std::collections::HashMap;
use std::path::Path;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::config::Config;

const STATE_FILE: &str = "/opt/polymarket-weather/positions.json";
const RESOLVED_FILE: &str = "/opt/polymarket-weather/resolved.json";

/// Tracks a partially or fully resolved cluster's payout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedInfo {
    /// Total payout received from redeemed (winning) positions.
    pub payout: f64,
    /// Cost of the redeemed positions (so we can calculate total cluster cost).
    pub redeemed_cost: f64,
    /// Label of the winning bucket (e.g., "17°C", "44-45°F").
    pub winner_label: String,
}

/// An open position held to market resolution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenPosition {
    pub market_id: String,
    pub condition_id: String,
    pub token_id: String,
    pub side: String,
    pub shares: f64,
    pub entry_price: f64,
    pub cost_usd: f64,
    pub order_id: String,
    pub entry_time: DateTime<Utc>,
    pub event_slug: String,
    pub city: String,
    #[serde(default)]
    pub neg_risk: bool,
    pub temp_range: (f64, f64),
    pub end_date: Option<String>,
}

#[derive(Debug)]
pub struct RiskDecision {
    pub approved: bool,
    pub position_size_usd: f64,
    pub rejection_reason: Option<String>,
}

/// Portfolio-level risk state.
pub struct RiskState {
    pub initial_capital: f64,
    pub current_capital: f64,
    pub peak_capital: f64,
    pub positions: HashMap<String, OpenPosition>,
    pub daily_pnl: f64,
    pub daily_trades: u32,
    pub consecutive_losses: u32,
    pub max_drawdown: f64,
    pub total_wins: u32,
    /// Accumulated cost of abandoned/dead-weight positions from rebalancing, per event
    pub sunk_costs: HashMap<String, f64>,
    pub total_losses: u32,
    /// Tracks payouts from redeemed positions per event_slug.
    /// Used to calculate accurate P&L when remaining cluster positions are cleaned up.
    pub resolved_payouts: HashMap<String, ResolvedInfo>,
}

impl RiskState {
    pub fn new(initial_capital: f64) -> Self {
        Self {
            initial_capital,
            current_capital: initial_capital,
            peak_capital: initial_capital,
            positions: HashMap::new(),
            daily_pnl: 0.0,
            daily_trades: 0,
            consecutive_losses: 0,
            max_drawdown: 0.0,
            total_wins: 0,
            sunk_costs: {
                let mut m = HashMap::new();
                // Paris 14°C was purchased for $0.51, sold/lost during rebalance
                m.insert("highest-temperature-in-paris-on-march-17-2026".to_string(), 0.51);
                m
            },
            total_losses: 0,
            resolved_payouts: HashMap::new(),
        }
    }

    pub fn current_drawdown(&self) -> f64 {
        if self.peak_capital <= 0.0 {
            return 0.0;
        }
        (self.peak_capital - self.current_capital) / self.peak_capital
    }

    pub fn available_capital(&self) -> f64 {
        let deployed: f64 = self.positions.values().map(|p| p.cost_usd).sum();
        self.current_capital - deployed
    }

    /// Check if we can trade (drawdown, consecutive losses, daily loss limit).
    pub fn can_trade(&self, config: &Config) -> Result<(), String> {
        if self.current_drawdown() >= config.max_daily_loss_pct {
            return Err(format!("drawdown {:.1}%", self.current_drawdown() * 100.0));
        }
        if self.consecutive_losses >= config.consecutive_loss_limit {
            return Err(format!("{} consecutive losses", self.consecutive_losses));
        }
        let daily_loss_pct = (self.daily_pnl.min(0.0).abs()) / self.initial_capital.max(1.0);
        if daily_loss_pct >= config.max_daily_loss_pct {
            return Err("daily loss limit hit".into());
        }
        Ok(())
    }

    /// Record that a position was opened, and persist to disk.
    pub fn record_open(&mut self, position: OpenPosition) {
        self.daily_trades += 1;
        self.positions.insert(position.market_id.clone(), position);
        self.save_positions();
    }

    /// Record that a position resolved.
    pub fn record_resolution(&mut self, market_id: &str, pnl: f64) {
        self.positions.remove(market_id);
        self.daily_pnl += pnl;
        self.current_capital += pnl;

        if pnl >= 0.0 {
            self.total_wins += 1;
            self.consecutive_losses = 0;
        } else {
            self.total_losses += 1;
            self.consecutive_losses += 1;
        }

        if self.current_capital > self.peak_capital {
            self.peak_capital = self.current_capital;
        }
        let dd = self.current_drawdown();
        if dd > self.max_drawdown {
            self.max_drawdown = dd;
        }
    }

    pub fn summary(&self) -> String {
        let deployed: f64 = self.positions.values().map(|p| p.cost_usd).sum();
        format!(
            "Capital: ${:.2} (${:.2} free + ${:.2} deployed) | Positions: {} | P&L: ${:+.2} | DD: {:.1}% | W/L: {}/{}",
            self.current_capital,
            self.current_capital - deployed,
            deployed,
            self.positions.len(),
            self.daily_pnl,
            self.current_drawdown() * 100.0,
            self.total_wins,
            self.total_losses,
        )
    }

    /// Save positions to disk so they survive restarts.
    pub fn save_positions(&self) {
        let positions: Vec<&OpenPosition> = self.positions.values().collect();
        match serde_json::to_string_pretty(&positions) {
            Ok(json) => {
                if let Err(e) = std::fs::write(STATE_FILE, &json) {
                    tracing::warn!("Failed to save positions: {e}");
                }
            }
            Err(e) => tracing::warn!("Failed to serialize positions: {e}"),
        }
    }

    /// Record a payout from a redeemed (winning) position.
    pub fn record_payout(&mut self, event_slug: &str, payout: f64, cost: f64, winner_label: &str) {
        let entry = self.resolved_payouts.entry(event_slug.to_string()).or_insert(ResolvedInfo {
            payout: 0.0,
            redeemed_cost: 0.0,
            winner_label: String::new(),
        });
        entry.payout += payout;
        entry.redeemed_cost += cost;
        if !winner_label.is_empty() {
            entry.winner_label = winner_label.to_string();
        }
        self.save_resolved();
    }

    /// Save resolved payouts to disk.
    pub fn save_resolved(&self) {
        match serde_json::to_string_pretty(&self.resolved_payouts) {
            Ok(json) => {
                if let Err(e) = std::fs::write(RESOLVED_FILE, &json) {
                    tracing::warn!("Failed to save resolved payouts: {e}");
                }
            }
            Err(e) => tracing::warn!("Failed to serialize resolved payouts: {e}"),
        }
    }

    /// Load resolved payouts from disk.
    pub fn load_resolved(&mut self) {
        let path = Path::new(RESOLVED_FILE);
        if !path.exists() {
            return;
        }
        match std::fs::read_to_string(path) {
            Ok(json) => {
                match serde_json::from_str::<HashMap<String, ResolvedInfo>>(&json) {
                    Ok(payouts) => {
                        tracing::info!("Loaded {} resolved payout records", payouts.len());
                        self.resolved_payouts = payouts;
                    }
                    Err(e) => tracing::warn!("Failed to parse resolved file: {e}"),
                }
            }
            Err(e) => tracing::warn!("Failed to read resolved file: {e}"),
        }
    }

    /// Clean up a fully resolved event: remove positions, sunk costs, and resolved payouts.
    pub fn cleanup_resolved_event(&mut self, event_slug: &str) {
        let market_ids: Vec<String> = self.positions.iter()
            .filter(|(_, p)| p.event_slug == event_slug)
            .map(|(id, _)| id.clone())
            .collect();
        for mid in market_ids {
            self.positions.remove(&mid);
        }
        self.sunk_costs.remove(event_slug);
        self.resolved_payouts.remove(event_slug);
        self.save_positions();
        self.save_resolved();
    }

    /// Load positions from disk after restart.
    pub fn load_positions(&mut self) {
        let path = Path::new(STATE_FILE);
        if !path.exists() {
            return;
        }
        match std::fs::read_to_string(path) {
            Ok(json) => {
                match serde_json::from_str::<Vec<OpenPosition>>(&json) {
                    Ok(positions) => {
                        let count = positions.len();
                        let deployed: f64 = positions.iter().map(|p| p.cost_usd).sum();
                        for p in positions {
                            self.positions.insert(p.market_id.clone(), p);
                        }
                        tracing::info!(
                            "Loaded {} positions from disk (${:.2} deployed)",
                            count, deployed,
                        );
                        // Log each position
                        for p in self.positions.values() {
                            tracing::info!(
                                "  {} {} {} {:.0} shares @ ${:.3} (${:.2}) end={}",
                                p.city, p.side, p.event_slug,
                                p.shares, p.entry_price, p.cost_usd,
                                p.end_date.as_deref().unwrap_or("?"),
                            );
                        }
                    }
                    Err(e) => tracing::warn!("Failed to parse positions file: {e}"),
                }
            }
            Err(e) => tracing::warn!("Failed to read positions file: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> Config {
        Config {
            scan_interval_minutes: 5,
            min_edge: 0.08,
            kelly_fraction: 0.25,
            max_trade_usd: 100.0,
            max_position_pct: 0.05,
            max_concurrent_positions: 10,
            max_daily_loss_pct: 0.10,
            consecutive_loss_limit: 5,
            initial_capital: 10000.0,
            min_liquidity: 1000.0,
            lookahead_days: 3,
            live: false,
        }
    }

    #[test]
    fn initial_state() {
        let risk = RiskState::new(10000.0);
        assert_eq!(risk.current_drawdown(), 0.0);
        assert_eq!(risk.available_capital(), 10000.0);
    }

    #[test]
    fn drawdown_after_loss() {
        let mut risk = RiskState::new(10000.0);
        risk.record_resolution("m1", -500.0);
        assert!((risk.current_drawdown() - 0.05).abs() < 0.01);
    }

    #[test]
    fn consecutive_losses_tracked() {
        let mut risk = RiskState::new(10000.0);
        risk.record_resolution("m1", -100.0);
        risk.record_resolution("m2", -100.0);
        assert_eq!(risk.consecutive_losses, 2);
        risk.record_resolution("m3", 50.0);
        assert_eq!(risk.consecutive_losses, 0);
    }
}
