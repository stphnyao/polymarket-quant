use crate::risk::OpenPosition;

const BOT_NAME: &str = "polymarket-weather-rs";

/// Send a cluster health check notification.
pub async fn send_cluster_check(
    webhook_url: &str,
    event_slug: &str,
    city: &str,
    forecast_mean: f64,   // bias-corrected
    cluster_prob: f64,
    total_cost: f64,      // includes sunk costs
    total_bid_value: f64,
    cluster_edge: f64,
    cluster_pnl: f64,
    positions: &[&OpenPosition],
    sunk_costs: f64,
    raw_forecast: f64,    // raw model output before bias correction
    bias: f64,            // per-city bias applied
) {
    let color = if cluster_edge < -0.05 {
        0xe74c3c // red
    } else if cluster_edge < 0.05 {
        0xf39c12 // yellow
    } else {
        0x2ecc71 // green
    };

    let status = if cluster_edge < -0.10 {
        "🔴 EXIT ZONE"
    } else if cluster_edge < 0.0 {
        "🟡 NEGATIVE EDGE"
    } else if cluster_edge < 0.10 {
        "🟢 OK"
    } else {
        "🟢 STRONG"
    };

    let mut buckets_text = String::new();
    for pos in positions {
        let bucket = if pos.temp_range.0 == pos.temp_range.1 {
            format!("{:.0}°", pos.temp_range.0)
        } else {
            format!("{:.0}-{:.0}°", pos.temp_range.0, pos.temp_range.1)
        };
        let end = pos.end_date.as_deref().unwrap_or("?");
        buckets_text.push_str(&format!(
            "  {} YES {:.0} shares @ ${:.3}\n",
            bucket, pos.shares, pos.entry_price,
        ));
    }

    let pnl_pct = if total_cost > 0.0 { cluster_pnl / total_cost * 100.0 } else { 0.0 };

    // Include sunk costs note if any
    let cost_str = if total_cost != total_cost {
        format!("${:.2}", total_cost)
    } else {
        format!("${:.2}", total_cost)
    };

    // Expected payoff: if cluster wins, ONE bucket pays $1/share
    // Use min shares since payout is capped by smallest leg
    let min_shares: f64 = positions.iter().map(|p| p.shares).fold(f64::INFINITY, f64::min);
    let expected_payout = cluster_prob * min_shares;
    let expected_pnl = expected_payout - total_cost;
    let expected_roi = if total_cost > 0.0 { expected_pnl / total_cost * 100.0 } else { 0.0 };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("{} {} — Cluster Check", status, city),
            "fields": [
                { "name": "Event", "value": event_slug, "inline": false },
                { "name": "Forecast", "value": format!("{:.1}° raw → {:.1}° adj ({:+.1}° bias)", raw_forecast, forecast_mean, bias), "inline": false },
                { "name": "Cluster Prob", "value": format!("{:.0}%", cluster_prob * 100.0), "inline": true },
                { "name": "Edge", "value": format!("{:+.1}%", cluster_edge * 100.0), "inline": true },
                { "name": "Cost", "value": cost_str, "inline": true },
                { "name": "Bid Value", "value": format!("${:.2}", total_bid_value), "inline": true },
                { "name": "P&L (mark)", "value": format!("${:+.2} ({:+.1}%)", cluster_pnl, pnl_pct), "inline": true },
                { "name": "Expected", "value": format!("${:.2} payout → ${:+.2} ({:+.0}% ROI)", expected_payout, expected_pnl, expected_roi), "inline": true },
            ],
            "description": format!(
                "**Buckets:**\n```\n{}```{}",
                buckets_text.trim_end(),
                if sunk_costs > 0.01 {
                    format!("\n:wastebasket: **Rebalance loss:** -${:.2} _(sold 14° to shift cluster up)_", sunk_costs)
                } else {
                    String::new()
                }
            ),
            "color": color,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Send a cluster buy notification.
pub async fn send_cluster_buy(
    webhook_url: &str,
    city: &str,
    event_slug: &str,
    model: &str,
    cluster_prob: f64,
    cluster_edge: f64,
    shares_each: f64,
    total_cost: f64,
    legs_filled: usize,
    buckets: &[(String, f64)], // (label, buy_price)
) {
    let mut buckets_text = String::new();
    for (label, price) in buckets {
        buckets_text.push_str(&format!(
            "  {} YES @ ${:.3} × {:.0} = ${:.2}\n",
            label, price, shares_each, price * shares_each,
        ));
    }

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("🟦 BUY CLUSTER — {} ({}/3 filled)", city, legs_filled),
            "fields": [
                { "name": "Event", "value": event_slug, "inline": false },
                { "name": "Model", "value": model, "inline": true },
                { "name": "Cluster Prob", "value": format!("{:.0}%", cluster_prob * 100.0), "inline": true },
                { "name": "Edge", "value": format!("{:+.1}%", cluster_edge * 100.0), "inline": true },
                { "name": "Shares Each", "value": format!("{:.0}", shares_each), "inline": true },
                { "name": "Total Cost", "value": format!("${:.2}", total_cost), "inline": true },
            ],
            "description": format!("**Buckets:**\n```\n{}```", buckets_text.trim_end()),
            "color": 0x3498db,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Send a cluster exit notification.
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
    let emoji = if cluster_pnl >= 0.0 { "✅" } else { "🔴" };
    let pnl_pct = if total_cost > 0.0 { cluster_pnl / total_cost * 100.0 } else { 0.0 };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("{} CLUSTER EXIT — {}", emoji, city),
            "fields": [
                { "name": "Event", "value": event_slug, "inline": false },
                { "name": "Reason", "value": reason, "inline": false },
                { "name": "Cost", "value": format!("${:.2}", total_cost), "inline": true },
                { "name": "Received", "value": format!("${:.2}", total_received), "inline": true },
                { "name": "P&L", "value": format!("${:+.2} ({:+.1}%)", cluster_pnl, pnl_pct), "inline": true },
            ],
            "color": color,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Send a cluster resolution notification — market resolved, showing actual P&L.
pub async fn send_cluster_resolution(
    webhook_url: &str,
    city: &str,
    event_slug: &str,
    winner_label: Option<&str>,
    total_cost: f64,
    sunk_costs: f64,
    total_payout: f64,
    buckets_info: &[(String, f64, f64, bool)], // (label, entry_price, shares, is_winner)
) {
    let all_in_cost = total_cost + sunk_costs;
    let net_pnl = total_payout - all_in_cost;
    let roi = if all_in_cost > 0.0 { net_pnl / all_in_cost * 100.0 } else { 0.0 };
    let color = if net_pnl >= 0.0 { 0x2ecc71 } else { 0xe74c3c };
    let emoji = if net_pnl >= 0.0 { "🏆" } else { "💀" };

    let result_text = match winner_label {
        Some(b) => format!("Winner: **{}** — ${:.2} payout", b, total_payout),
        None => "No winner — all buckets lost".to_string(),
    };

    let mut buckets_text = String::new();
    for (label, price, shares, is_winner) in buckets_info {
        let marker = if *is_winner { "✅" } else { "❌" };
        buckets_text.push_str(&format!(
            "  {} {} {:.0} shares @ ${:.3} (${:.2})\n",
            marker, label, shares, price, price * shares,
        ));
    }

    let cost_str = if sunk_costs > 0.01 {
        format!("${:.2} (incl ${:.2} rebalance)", all_in_cost, sunk_costs)
    } else {
        format!("${:.2}", all_in_cost)
    };

    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("{} RESOLVED — {}", emoji, city),
            "fields": [
                { "name": "Event", "value": event_slug, "inline": false },
                { "name": "Result", "value": result_text, "inline": false },
                { "name": "Total Cost", "value": cost_str, "inline": true },
                { "name": "Payout", "value": format!("${:.2}", total_payout), "inline": true },
                { "name": "P&L", "value": format!("${:+.2} ({:+.1}%)", net_pnl, roi), "inline": true },
            ],
            "description": format!("**Buckets:**\n```\n{}```", buckets_text.trim_end()),
            "color": color,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Send a forecast change notification.
pub async fn send_forecast_change(
    webhook_url: &str,
    changes: &[(String, f64, f64, f64)], // (city, old_mean, new_mean, std_dev)
) {
    if changes.is_empty() {
        return;
    }

    let mut text = String::new();
    for (city, old, new, std) in changes {
        let delta = new - old;
        let arrow = if delta > 0.5 { "⬆" } else if delta < -0.5 { "⬇" } else { "➡" };
        text.push_str(&format!(
            "{} **{}**: {:.1}° → {:.1}° ({:+.1}°) std={:.1}\n",
            arrow, city, old, new, delta, std,
        ));
    }

    let payload = serde_json::json!({
        "embeds": [{
            "title": "🌡 Forecast Update",
            "description": text,
            "color": 0xf39c12,
            "footer": { "text": BOT_NAME },
            "timestamp": chrono::Utc::now().to_rfc3339(),
        }]
    });

    send_webhook(webhook_url, &payload).await;
}

/// Send an error alert.
pub async fn send_error(webhook_url: &str, component: &str, error: &str, context: &str) {
    let payload = serde_json::json!({
        "embeds": [{
            "title": format!("🚨 ERROR — {}", component),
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
