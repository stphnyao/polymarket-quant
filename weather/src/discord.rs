use crate::risk::OpenPosition;

const BOT_NAME: &str = "polymarket-weather-rs";

/// Build a Wunderground history link from city station and event slug.
fn wunderground_link(station: &str, event_slug: &str) -> Option<String> {
    let parts: Vec<&str> = event_slug.split('-').collect();
    if parts.len() < 3 {
        return None;
    }
    let year = parts.last()?;
    let day = parts.get(parts.len() - 2)?;
    let month_name = parts.get(parts.len() - 3)?;
    let month_num = match month_name.to_lowercase().as_str() {
        "january" => 1, "february" => 2, "march" => 3, "april" => 4,
        "may" => 5, "june" => 6, "july" => 7, "august" => 8,
        "september" => 9, "october" => 10, "november" => 11, "december" => 12,
        _ => return None,
    };
    let path = match &station[..1] {
        "K" => {
            match station {
                "KMIA" => "us/fl/miami/KMIA",
                "KDAL" => "us/tx/dallas/KDAL",
                "KLGA" => "us/ny/new-york-city/KLGA",
                "KATL" => "us/ga/atlanta/KATL",
                "KORD" => "us/il/chicago/KORD",
                "KSEA" => "us/wa/seattle/KSEA",
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(format!(
        "https://www.wunderground.com/history/daily/{}/date/{}-{}-{}",
        path, year, month_num, day,
    ))
}

fn station_for_city(city: &str) -> &'static str {
    match city {
        "Miami" => "KMIA",
        "Dallas" => "KDAL",
        "NYC" => "KLGA",
        "Atlanta" => "KATL",
        "Chicago" => "KORD",
        "Seattle" => "KSEA",
        "London" => "EGLC",
        "Paris" => "LFPG",
        "Tokyo" => "RJTT",
        "Seoul" => "RKSI",
        _ => "",
    }
}

/// Buy notification — shows MC vs Gaussian, per-bucket edge, NOMADS info.
pub async fn send_cluster_buy(
    webhook_url: &str,
    city: &str,
    event_slug: &str,
    model: &str,
    cluster_prob: f64,
    total_cost: f64,
    legs_filled: usize,
    total_legs: usize,
    buckets: &[(String, f64, f64, f64)], // (label, shares, buy_price, edge)
    days_to_resolution: i64,
    sigma_info: &str,
) {
    let mut buckets_text = String::new();
    for (label, shares, price, edge) in buckets {
        let cost = shares * price;
        let payout = shares * 1.0;
        let multiple = if cost > 0.0 { payout / cost } else { 0.0 };
        buckets_text.push_str(&format!(
            "  {} {:.0}sh @ ${:.3} = ${:.2} \u{2192}${:.0} ({:.0}x) edge={:+.0}%\n",
            label, shares, price, cost, payout, multiple, edge * 100.0,
        ));
    }

    let total_payout: f64 = buckets.iter().map(|(_, s, _, _)| s).sum();
    let multiple = if total_cost > 0.0 { total_payout / total_cost } else { 0.0 };

    let event_link = wunderground_link(station_for_city(city), event_slug)
        .map(|link| format!("[{}]({})", event_slug, link))
        .unwrap_or_else(|| event_slug.to_string());

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("\u{1f7e6} BUY \u{2014} {} (d-{})", city, days_to_resolution),
            "fields": [
                { "name": "Event", "value": event_link, "inline": false },
                { "name": "Strategy", "value": format!("{} | {}", model, sigma_info), "inline": false },
                { "name": "Filled", "value": format!("{}/{}", legs_filled, total_legs), "inline": true },
                { "name": "Total Cost", "value": format!("${:.2}", total_cost), "inline": true },
                { "name": "Max Payout", "value": format!("${:.0} ({:.0}x)", total_payout, multiple), "inline": true },
                { "name": "Cluster Prob", "value": format!("{:.0}%", cluster_prob * 100.0), "inline": true },
            ],
            "description": format!("**Buckets (hold \u{2192} resolution):**\n```\n{}```", buckets_text.trim_end()),
            "color": 0x3498db,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Position monitoring — shows per-bucket MC/Gaussian probs, bids, P&L.
pub async fn send_position_monitor(
    webhook_url: &str,
    city: &str,
    event_slug: &str,
    days_to_resolution: i64,
    forecast_mean: f64,
    nomads_info: &str,
    total_cost: f64,
    total_bid_value: f64,
    cluster_pnl: f64,
    mc_prob: f64,
    gauss_prob: f64,
    bucket_details: &[(String, f64, f64, f64, f64, f64, f64)], // (label, shares, entry, bid, mc_p, gauss_p, pnl)
) {
    let color = if cluster_pnl >= 0.0 { 0x2ecc71 } else { 0xe74c3c };
    let pnl_pct = if total_cost > 0.0 { cluster_pnl / total_cost * 100.0 } else { 0.0 };

    let mut buckets_text = String::new();
    for (label, shares, entry, bid, mc_p, gauss_p, pnl) in bucket_details {
        let bid_change = if *entry > 0.0 { (bid / entry - 1.0) * 100.0 } else { 0.0 };
        buckets_text.push_str(&format!(
            "  {} {:.0}sh entry=${:.3} bid=${:.3} ({:+.0}%)\n    MC={:.0}% Gauss={:.0}% pnl=${:+.2}\n",
            label, shares, entry, bid, bid_change, mc_p * 100.0, gauss_p * 100.0, pnl,
        ));
    }

    let event_link = wunderground_link(station_for_city(city), event_slug)
        .map(|link| format!("[{}]({})", event_slug, link))
        .unwrap_or_else(|| event_slug.to_string());

    let prob_comparison = if (mc_prob - gauss_prob).abs() > 0.05 {
        if mc_prob > gauss_prob {
            format!("MC {:.0}% > Gauss {:.0}% \u{2014} MC sees more tail probability", mc_prob * 100.0, gauss_prob * 100.0)
        } else {
            format!("MC {:.0}% < Gauss {:.0}% \u{2014} MC more conservative", mc_prob * 100.0, gauss_prob * 100.0)
        }
    } else {
        format!("MC {:.0}% \u{2248} Gauss {:.0}%", mc_prob * 100.0, gauss_prob * 100.0)
    };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("\u{1f4ca} {} \u{2014} d-{} Monitor", city, days_to_resolution),
            "fields": [
                { "name": "Event", "value": event_link, "inline": false },
                { "name": "HRRR Forecast", "value": format!("{:.0}\u{00b0}F ({})", forecast_mean, nomads_info), "inline": false },
                { "name": "Probability", "value": prob_comparison, "inline": false },
                { "name": "Cost", "value": format!("${:.2}", total_cost), "inline": true },
                { "name": "Bid Value", "value": format!("${:.2}", total_bid_value), "inline": true },
                { "name": "P&L", "value": format!("${:+.2} ({:+.0}%)", cluster_pnl, pnl_pct), "inline": true },
            ],
            "description": format!("**Positions:**\n```\n{}```", buckets_text.trim_end()),
            "color": color,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Early realization / exit notification.
pub async fn send_cluster_exit(
    webhook_url: &str,
    city: &str,
    event_slug: &str,
    reason: &str,
    cluster_pnl: f64,
    total_cost: f64,
    total_received: f64,
) {
    let color = if cluster_pnl >= 0.0 { 0x2ecc71 } else { 0xe74c3c };
    let emoji = if cluster_pnl >= 0.0 { "\u{2705}" } else { "\u{1f534}" };
    let pnl_pct = if total_cost > 0.0 { cluster_pnl / total_cost * 100.0 } else { 0.0 };
    let multiple = if total_cost > 0.0 { total_received / total_cost } else { 0.0 };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("{} {} \u{2014} {}", emoji, city, reason),
            "fields": [
                { "name": "Event", "value": event_slug, "inline": false },
                { "name": "Cost", "value": format!("${:.2}", total_cost), "inline": true },
                { "name": "Received", "value": format!("${:.2} ({:.0}x)", total_received, multiple), "inline": true },
                { "name": "P&L", "value": format!("${:+.2} ({:+.1}%)", cluster_pnl, pnl_pct), "inline": true },
            ],
            "color": color,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Resolution notification.
pub async fn send_cluster_resolution(
    webhook_url: &str,
    city: &str,
    event_slug: &str,
    winner_label: Option<&str>,
    total_cost: f64,
    sunk_costs: f64,
    total_payout: f64,
    buckets_info: &[(String, f64, f64, bool)],
) {
    let all_in_cost = total_cost + sunk_costs;
    let net_pnl = total_payout - all_in_cost;
    let roi = if all_in_cost > 0.0 { net_pnl / all_in_cost * 100.0 } else { 0.0 };
    let color = if net_pnl >= 0.0 { 0x2ecc71 } else { 0xe74c3c };
    let emoji = if net_pnl >= 0.0 { "\u{1f3c6}" } else { "\u{1f480}" };

    let result_text = match winner_label {
        Some(b) => format!("Winner: **{}** \u{2014} ${:.2} payout", b, total_payout),
        None => "No winner \u{2014} all buckets lost".to_string(),
    };

    let mut buckets_text = String::new();
    for (label, price, shares, is_winner) in buckets_info {
        let marker = if *is_winner { "\u{2705}" } else { "\u{274c}" };
        let pnl = if *is_winner { shares * 1.0 - price * shares } else { -(price * shares) };
        buckets_text.push_str(&format!(
            "  {} {} {:.0}sh @ ${:.3} pnl=${:+.2}\n",
            marker, label, shares, price, pnl,
        ));
    }

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("{} RESOLVED \u{2014} {}", emoji, city),
            "fields": [
                { "name": "Event", "value": event_slug, "inline": false },
                { "name": "Result", "value": result_text, "inline": false },
                { "name": "Cost", "value": format!("${:.2}", all_in_cost), "inline": true },
                { "name": "Payout", "value": format!("${:.2}", total_payout), "inline": true },
                { "name": "P&L", "value": format!("${:+.2} ({:+.1}%)", net_pnl, roi), "inline": true },
            ],
            "description": format!("```\n{}```", buckets_text.trim_end()),
            "color": color,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Forecast change notification.
pub async fn send_forecast_change(
    webhook_url: &str,
    changes: &[(String, String, f64, f64, f64)],
) {
    if changes.is_empty() {
        return;
    }

    let mut text = String::new();
    for (city, date, old, new, _std) in changes {
        let delta = new - old;
        let arrow = if delta > 1.0 { "\u{2b06}" } else if delta < -1.0 { "\u{2b07}" } else { "\u{27a1}" };
        text.push_str(&format!(
            "{} **{} ({})**: {:.0}\u{00b0} \u{2192} {:.0}\u{00b0} ({:+.0}\u{00b0})\n",
            arrow, city, date, old, new, delta,
        ));
    }

    let payload = serde_json::json!({
        "embeds": [{
            "title": "\u{1f321} Forecast Update",
            "description": text,
            "color": 0xf39c12,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Error alert.
pub async fn send_error(webhook_url: &str, component: &str, error: &str, context: &str) {
    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("\u{1f6a8} ERROR \u{2014} {}", component),
            "description": format!("**Error:** {}\n**Context:** {}", error, context),
            "color": 0xe74c3c,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

async fn send_webhook(url: &str, payload: &serde_json::Value) {
    let http = reqwest::Client::new();
    if let Err(e) = http
        .post(url)
        .json(payload)
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await
    {
        tracing::warn!("Discord webhook failed: {e}");
    }
}
