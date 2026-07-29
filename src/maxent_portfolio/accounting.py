"""Single source of truth for portfolio return, cost, and drift arithmetic.

Both :class:`~maxent_portfolio.env.PortfolioEnv` and every benchmark strategy
run their bookkeeping through :func:`rebalance_and_accrue`, so the agent and
all baselines live under an identical cost/drift model.

Weight vectors have ``n_risky + 1`` entries with the cash bucket last.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepResult:
    gross_return: float
    net_return: float
    cost: float
    turnover: float
    drifted_weights: np.ndarray


def apply_turnover_cap(prev_weights: np.ndarray, target_weights: np.ndarray, turnover_cap: float | None) -> np.ndarray:
    """Shrink the trade toward ``prev_weights`` so L1 turnover stays within the cap.

    The blend is convex, so a capped target remains on the simplex.
    """
    if turnover_cap is None:
        return target_weights
    turnover = float(np.abs(target_weights - prev_weights).sum())
    if turnover <= turnover_cap or turnover <= 1e-12:
        return target_weights
    fraction = turnover_cap / turnover
    return prev_weights + fraction * (target_weights - prev_weights)


def rebalance_and_accrue(
    prev_weights: np.ndarray,
    target_weights: np.ndarray,
    asset_returns: np.ndarray,
    rf_daily: float = 0.0,
    cost_rate: float = 0.0,
    turnover_cap: float | None = None,
) -> StepResult:
    """Rebalance from ``prev_weights`` to ``target_weights`` and accrue one period.

    - ``turnover`` is the L1 distance from the previous (post-drift) weights.
    - ``cost = cost_rate * turnover`` is charged against the whole portfolio:
      ``net = (1 - cost) * (1 + gross) - 1``.
    - The cash bucket (last entry) accrues ``rf_daily`` instead of an asset return.
    - ``drifted_weights`` are the holdings after this period's returns, i.e. the
      starting point for the next period's turnover.
    """
    prev_weights = np.asarray(prev_weights, dtype=np.float64)
    target_weights = np.asarray(target_weights, dtype=np.float64)
    asset_returns = np.asarray(asset_returns, dtype=np.float64)

    target_weights = apply_turnover_cap(prev_weights, target_weights, turnover_cap)
    turnover = float(np.abs(target_weights - prev_weights).sum())
    cost = cost_rate * turnover

    growth = np.concatenate([1.0 + asset_returns, [1.0 + rf_daily]])
    gross = float(target_weights @ growth) - 1.0
    net = (1.0 - cost) * (1.0 + gross) - 1.0

    portfolio_growth = max(1.0 + gross, 1e-8)
    drifted = target_weights * growth / portfolio_growth

    return StepResult(
        gross_return=gross,
        net_return=net,
        cost=float(cost),
        turnover=turnover,
        drifted_weights=drifted.astype(np.float32),
    )
