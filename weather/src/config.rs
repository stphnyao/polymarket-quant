use clap::Parser;

#[derive(Parser, Debug, Clone)]
#[command(name = "polymarket-weather", about = "Polymarket Weather Forecast Arbitrage")]
pub struct Config {
    /// Scan interval in minutes
    #[arg(long, default_value = "5")]
    pub scan_interval_minutes: u64,

    /// Minimum edge to trade (0.08 = 8%)
    #[arg(long, default_value = "0.08")]
    pub min_edge: f64,

    /// Kelly fraction for position sizing (0.25 = quarter-Kelly)
    #[arg(long, default_value = "0.25")]
    pub kelly_fraction: f64,

    /// Maximum trade size in USD
    #[arg(long, default_value = "2.0")]
    pub max_trade_usd: f64,

    /// Maximum position size as fraction of bankroll
    #[arg(long, default_value = "0.10")]
    pub max_position_pct: f64,

    /// Maximum concurrent open positions
    #[arg(long, default_value = "5")]
    pub max_concurrent_positions: u32,

    /// Maximum daily loss as fraction of initial capital
    #[arg(long, default_value = "0.10")]
    pub max_daily_loss_pct: f64,

    /// Stop trading after N consecutive losses
    #[arg(long, default_value = "5")]
    pub consecutive_loss_limit: u32,

    /// Initial trading capital in USD
    #[arg(long, default_value = "20.0")]
    pub initial_capital: f64,

    /// Minimum market liquidity in USD
    #[arg(long, default_value = "1000.0")]
    pub min_liquidity: f64,

    /// Days ahead to scan for markets (0 = today only)
    #[arg(long, default_value = "3")]
    pub lookahead_days: u32,

    /// Run live (default is dry-run)
    #[arg(long)]
    pub live: bool,
}

impl Config {
    pub fn is_dry_run(&self) -> bool {
        !self.live
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            scan_interval_minutes: 5,
            min_edge: 0.08,
            kelly_fraction: 0.25,
            max_trade_usd: 2.0,
            max_position_pct: 0.10,
            max_concurrent_positions: 5,
            max_daily_loss_pct: 0.10,
            consecutive_loss_limit: 5,
            initial_capital: 20.0,
            min_liquidity: 1000.0,
            lookahead_days: 3,
            live: false,
        }
    }
}
