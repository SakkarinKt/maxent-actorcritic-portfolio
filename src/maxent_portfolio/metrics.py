from __future__ import annotations

import numpy as np


def compute_metrics(
    returns: np.ndarray,
    turnover: np.ndarray | None = None,
    periods_per_year: int = 252,
    gross_returns: np.ndarray | None = None,
) -> dict[str, float]:
    """Point-estimate performance metrics on a (net) daily return series."""
    returns = np.asarray(returns, dtype=np.float64)
    turnover = np.asarray(turnover if turnover is not None else np.zeros_like(returns), dtype=np.float64)
    if returns.size == 0:
        raise ValueError("Returns array cannot be empty")

    cumulative = float(np.prod(1.0 + returns) - 1.0)
    annualized_return = float((1.0 + cumulative) ** (periods_per_year / max(1, returns.size)) - 1.0)
    volatility = float(np.std(returns) * np.sqrt(periods_per_year))
    sharpe = float(np.mean(returns) / (np.std(returns) + 1e-12) * np.sqrt(periods_per_year))

    downside = returns[returns < 0.0]
    downside_std = float(np.std(downside)) if downside.size else 0.0
    sortino = float(np.mean(returns) / (downside_std + 1e-12) * np.sqrt(periods_per_year))

    equity_curve = np.cumprod(1.0 + returns)
    running_peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_peak) / np.clip(running_peak, 1e-12, None)
    max_drawdown = float(drawdown.min())
    calmar = float(annualized_return / max(1e-12, abs(max_drawdown)))

    tail_count = max(1, int(np.ceil(returns.size * 0.05)))
    cvar_5 = float(np.sort(returns)[:tail_count].mean())
    hit_rate = float(np.mean(returns > 0.0))

    metrics = {
        "cumulative_return": cumulative,
        "annualized_return": annualized_return,
        "volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "cvar_5": cvar_5,
        "hit_rate": hit_rate,
        "turnover": float(np.mean(turnover)),
        "annual_turnover": float(np.mean(turnover) * periods_per_year),
    }

    if gross_returns is not None:
        gross_returns = np.asarray(gross_returns, dtype=np.float64)
        gross_cumulative = float(np.prod(1.0 + gross_returns) - 1.0)
        gross_annualized = float((1.0 + gross_cumulative) ** (periods_per_year / max(1, gross_returns.size)) - 1.0)
        metrics["cost_drag"] = float(gross_annualized - annualized_return)
    return metrics


def information_ratio(returns: np.ndarray, benchmark_returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualized information ratio of daily active returns vs a benchmark series."""
    active = np.asarray(returns, dtype=np.float64) - np.asarray(benchmark_returns, dtype=np.float64)
    if active.size == 0:
        raise ValueError("Return series cannot be empty")
    return float(np.mean(active) / (np.std(active) + 1e-12) * np.sqrt(periods_per_year))
