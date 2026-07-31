"""Generic BET/PASS decision logic — shared across all sports.

Every sport's predict_today.py copy-pastes a near-identical block:

  1. compute p_my for each side (p_blend → flip if betting p2/away)
  2. pick side by edge sign or p_blend vs p_pm_mid
  3. compute fill = best_ask + taker buffer
  4. require p_my - fill ≥ edge_threshold (honest economic edge)
  5. Kelly stake, capped at depth_fraction × orderbook depth, floored at min_stake
  6. emit BET / PASS / SKIP

This module centralizes that logic. Sport-specific bits (player names,
race, league, market metadata) are handed in via the `extras` dict and
flow through to the returned Decision unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kelly import kelly_fraction


@dataclass
class Decision:
    """Result of evaluating one event against the bundle."""
    decision: str               # "BET" | "PASS"
    side: Optional[str]         # canonical side label (e.g. "p1"/"p2", "home"/"away")
    fill: Optional[float]       # ask + taker buffer (None if PASS pre-side)
    stake: float                # 0.0 on PASS
    p_my: Optional[float]       # model P(pick wins) — flipped to bet side
    p_pm_pick: Optional[float]  # market mid P(pick wins) — flipped to bet side
    edge_mid: float             # p_blend_canonical - p_pm_canonical (legacy gate)
    edge_vs_ask: Optional[float]  # honest edge: p_my - fill
    ev_per_dollar: Optional[float]  # expected $ return per $1 bet
    depth_avail: Optional[float]    # USD depth on the pick side
    skip_reason: Optional[str]      # why we passed (for logging)


# Side labels per sport convention. The first element is "canonical p1/home"
# side (positive edge_mid means bet this); second is the opposite.
DEFAULT_SIDES = ("p1", "p2")


def decide(p_blend_canonical: float, p_pm_canonical: float,
             best_ask_canonical: float, best_ask_opposite: float,
             depth_canonical_usd: float, depth_opposite_usd: float,
             bankroll: float, edge_threshold: float,
             kelly_frac: float, min_stake: float,
             taker_buffer: float = 0.01,
             depth_fraction: float = 0.5,
             sides: tuple[str, str] = DEFAULT_SIDES) -> Decision:
    """Run the standard decision pipeline.

    All probabilities are in the CANONICAL frame (e.g. p1 / home).
    The function picks the BET side from the sign of (p_blend - p_pm)
    and applies the dual gate:
      (a) |edge_mid| ≥ edge_threshold  (the α/γ-fit signal)
      (b) p_my - fill   ≥ edge_threshold  (honest break-even check)

    Returns a Decision dataclass capturing every relevant intermediate
    value so the caller can write a rich CSV row and Discord embed.
    """
    edge_mid = p_blend_canonical - p_pm_canonical

    # Side gate: must beat the mid edge threshold to even consider
    if abs(edge_mid) < edge_threshold:
        return Decision(
            decision="PASS", side=None, fill=None, stake=0.0,
            p_my=None, p_pm_pick=None,
            edge_mid=edge_mid, edge_vs_ask=None, ev_per_dollar=None,
            depth_avail=None, skip_reason="edge_mid below threshold",
        )

    if edge_mid > 0:
        side = sides[0]
        fill = min(best_ask_canonical + taker_buffer, 0.99)
        p_my = p_blend_canonical
        p_pm_pick = p_pm_canonical
        depth_avail = depth_canonical_usd
    else:
        side = sides[1]
        fill = min(best_ask_opposite + taker_buffer, 0.99)
        p_my = 1.0 - p_blend_canonical
        p_pm_pick = 1.0 - p_pm_canonical
        depth_avail = depth_opposite_usd

    # Honest economic edge — must beat the actual ask we pay
    edge_vs_ask = p_my - fill
    if edge_vs_ask < edge_threshold:
        return Decision(
            decision="PASS", side=side, fill=fill, stake=0.0,
            p_my=p_my, p_pm_pick=p_pm_pick,
            edge_mid=edge_mid, edge_vs_ask=edge_vs_ask,
            ev_per_dollar=None, depth_avail=depth_avail,
            skip_reason="edge_vs_ask below threshold",
        )

    # Kelly + depth cap
    kpct = kelly_fraction(p_my, fill)
    stake_unbounded = bankroll * kelly_frac * kpct
    stake = min(stake_unbounded, depth_fraction * depth_avail)
    stake = round(stake, 2)
    if stake < min_stake:
        return Decision(
            decision="PASS", side=side, fill=fill, stake=0.0,
            p_my=p_my, p_pm_pick=p_pm_pick,
            edge_mid=edge_mid, edge_vs_ask=edge_vs_ask,
            ev_per_dollar=None, depth_avail=depth_avail,
            skip_reason="stake below min after depth cap",
        )

    ev_per_dollar = p_my * (1.0 / max(fill, 1e-3) - 1) - (1 - p_my)
    return Decision(
        decision="BET", side=side, fill=fill, stake=stake,
        p_my=p_my, p_pm_pick=p_pm_pick,
        edge_mid=edge_mid, edge_vs_ask=edge_vs_ask,
        ev_per_dollar=ev_per_dollar, depth_avail=depth_avail,
        skip_reason=None,
    )
