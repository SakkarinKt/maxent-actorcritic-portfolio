from __future__ import annotations

from typing import Dict

import numpy as np


def compute_metrics(returns: np.ndarray, turnover: np.ndarray | None = None, periods_per_year: int = 252) -> Dict[str, float]:
    returns = np.asarray(returns, dtype=np.float64)
    turnover = np.asarray(turnover if turnover is not None else np.zeros_like(returns), dtype=np.float64)
    if returns.size == 0:
        raise ValueError("Returns array cannot be empty")

    cumulative = float(np.prod(1.0 + returns) - 1.0)
    annualized_return = float((1.0 + cumulative) ** (periods_per_year / max(1, returns.size)) - 1.0)
    volatility = float(np.std(returns) * np.sqrt(periods_per_year))
    sharpe = float(np.mean(returns) / (np.std(returns) + 1e-12) * np.sqrt(periods_per_year))
    equity_curve = np.cumprod(1.0 + returns)
    running_peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_peak) / np.clip(running_peak, 1e-12, None)
    max_drawdown = float(drawdown.min())

    return {
        "cumulative_return": cumulative,
        "annualized_return": annualized_return,
        "volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "turnover": float(np.mean(turnover)),
    }
