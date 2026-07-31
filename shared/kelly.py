"""Kelly criterion + stake-sizing helpers.

Replaces ~5 duplicate `def kelly_fraction(...)` implementations across
sport predict scripts. All sports use the same Kelly math:

    f* = (p_my - fill) / (1 - fill)

where `p_my` is the model's probability the BET wins and `fill` is the
fraction of the dollar paid per share (e.g. 0.79 means $0.79 to buy
a share that pays $1.00 on win).

The fractional-Kelly convention across our sports is `kelly_frac = 0.10`
(¼-Kelly's half) — set per-sport in each artifact bundle.
"""
from __future__ import annotations


def kelly_fraction(p_my: float, fill: float) -> float:
    """Full-Kelly fraction. Returns 0.0 if the bet has no edge or fill
    is at one of the price extremes."""
    if fill <= 0 or fill >= 1:
        return 0.0
    return max(0.0, min(1.0, (p_my - fill) / (1 - fill)))


def kelly_stake(bankroll: float, kelly_frac: float,
                  p_my: float, fill: float) -> float:
    """Dollar stake under fractional Kelly. Returns 0 if no edge."""
    return bankroll * kelly_frac * kelly_fraction(p_my, fill)


def depth_capped_stake(bankroll: float, kelly_frac: float,
                         p_my: float, fill: float,
                         depth_usd: float,
                         depth_fraction: float = 0.5) -> float:
    """Stake bounded by both Kelly AND a fraction of the available
    orderbook depth (to avoid eating the book on thin markets).

    `depth_usd`: cumulative USD of asks within the buyer's price tolerance.
    `depth_fraction`: max fraction of that depth we're willing to take
    in a single order (0.5 by default = take at most half the book).
    """
    raw = kelly_stake(bankroll, kelly_frac, p_my, fill)
    return min(raw, depth_fraction * depth_usd)
