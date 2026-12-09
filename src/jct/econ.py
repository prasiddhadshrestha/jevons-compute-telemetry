"""Layer B analytical economic rebound model for JCT.

Separates hardware/engineering energy ratio (r_e) from inference price ratio
(p1 / p0) and demand price elasticity (epsilon >= 0) to identify exact
break-even demand multipliers (m*) and critical elasticities (eps*).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ReboundPoint:
    """Single point on the Layer B Jevons rebound sensitivity surface."""

    r_e: float
    price_ratio: float
    elasticity: float
    demand_multiplier: float
    aggregate_energy_ratio: float
    regime: str


@dataclass(frozen=True)
class ReboundThresholdSummary:
    """Break-even thresholds for a given r_e and price reduction."""

    r_e: float
    price_ratio: float
    break_even_multiplier_m_star: float
    critical_elasticity_eps_star: float | None


def compute_breakeven_multiplier(r_e: float) -> float:
    """Return m* = 1 / r_e, the demand multiplier that erases energy savings."""
    if r_e <= 0.0:
        raise ValueError(f"r_e must be positive, got {r_e}")
    return round(1.0 / r_e, 4)


def compute_critical_elasticity(r_e: float, price_ratio: float) -> float | None:
    """Return eps* = ln(1 / r_e) / ln(p0 / p1) where E1 / E0 = 1.0."""
    if r_e <= 0.0:
        raise ValueError(f"r_e must be positive, got {r_e}")
    if not (0.0 < price_ratio <= 1.0):
        raise ValueError(f"price_ratio (p1/p0) must be in (0, 1], got {price_ratio}")
    if math.isclose(price_ratio, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return None
    return round(math.log(1.0 / r_e) / math.log(1.0 / price_ratio), 4)


def evaluate_rebound_point(
    r_e: float,
    price_ratio: float,
    elasticity: float,
) -> ReboundPoint:
    """Evaluate E1 / E0 = r_e * (p1 / p0)^(-epsilon) and classify regime."""
    if r_e <= 0.0:
        raise ValueError(f"r_e must be positive, got {r_e}")
    if not (0.0 < price_ratio <= 1.0):
        raise ValueError(f"price_ratio (p1/p0) must be in (0, 1], got {price_ratio}")
    if elasticity < 0.0:
        raise ValueError(f"elasticity must be non-negative, got {elasticity}")

    demand_multiplier = price_ratio ** (-elasticity)
    aggregate_energy_ratio = r_e * demand_multiplier

    if math.isclose(aggregate_energy_ratio, 1.0, rel_tol=0.0, abs_tol=1e-9):
        regime = "break_even"
    elif aggregate_energy_ratio < 1.0:
        regime = "savings_survive"
    else:
        regime = "jevons_rebound"

    return ReboundPoint(
        r_e=round(r_e, 4),
        price_ratio=round(price_ratio, 4),
        elasticity=round(elasticity, 4),
        demand_multiplier=round(demand_multiplier, 4),
        aggregate_energy_ratio=round(aggregate_energy_ratio, 4),
        regime=regime,
    )


def generate_rebound_surface(
    r_e: float,
    price_ratios: list[float],
    elasticities: list[float],
) -> list[ReboundPoint]:
    """Generate a 2D sensitivity surface over price_ratios x elasticities."""
    return [
        evaluate_rebound_point(r_e=r_e, price_ratio=p, elasticity=eps)
        for p in price_ratios
        for eps in elasticities
    ]


def summarize_phase1_economics(
    pilot_summary: dict[str, object],
    *,
    price_ratios: list[float] | None = None,
) -> dict[str, object]:
    """Compute Layer B thresholds from a summarize_pilot_blocks() dictionary."""
    raw_re = pilot_summary["engineering_energy_ratio_r_e"]
    if not isinstance(raw_re, (int, float, str)):
        raise TypeError(
            f"Expected numeric engineering_energy_ratio_r_e, got {type(raw_re).__name__}"
        )
    r_e_inc = float(raw_re)
    ratios = price_ratios or [0.75, 0.50, 0.40, 0.25]

    thresholds = [
        ReboundThresholdSummary(
            r_e=round(r_e_inc, 4),
            price_ratio=p,
            break_even_multiplier_m_star=compute_breakeven_multiplier(r_e_inc),
            critical_elasticity_eps_star=compute_critical_elasticity(r_e_inc, p),
        )
        for p in ratios
    ]

    return {
        "r_e_incremental": round(r_e_inc, 4),
        "break_even_multiplier_m_star": compute_breakeven_multiplier(r_e_inc),
        "thresholds": [
            {
                "price_ratio": t.price_ratio,
                "break_even_multiplier_m_star": t.break_even_multiplier_m_star,
                "critical_elasticity_eps_star": t.critical_elasticity_eps_star,
            }
            for t in thresholds
        ],
    }
