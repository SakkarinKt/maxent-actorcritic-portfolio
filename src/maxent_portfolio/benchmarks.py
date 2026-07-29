"""Rule-based baseline strategies, all run through the shared accountant.

Every strategy trades on exactly the dates the agent's evaluation env trades,
pays the same transaction costs, accrues the same cash rate, and drifts with
realized returns between rebalances — so agent-vs-baseline comparisons are
apples to apples.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .accounting import rebalance_and_accrue
from .env import normalize_weights
from .metrics import compute_metrics

# A strategy receives (step, dates_so_far, drifted_weights, returns_history) and
# returns target weights (n_assets, cash last) or None to hold current holdings.
StrategyFn = Callable[[int, pd.Index, np.ndarray, pd.DataFrame], "np.ndarray | None"]


def simulate_strategy(
    returns: pd.DataFrame,
    trading_index: pd.Index,
    strategy: StrategyFn,
    cost_rate: float,
    rf_daily: pd.Series | float = 0.0,
) -> pd.DataFrame:
    """Simulate a strategy over ``trading_index`` dates of the full ``returns`` frame."""
    n_assets = returns.shape[1] + 1
    weights = np.zeros(n_assets, dtype=np.float64)
    weights[-1] = 1.0

    if isinstance(rf_daily, pd.Series):
        rf_values = rf_daily.reindex(trading_index).fillna(0.0).to_numpy(dtype=np.float64)
    else:
        rf_values = np.full(len(trading_index), float(rf_daily), dtype=np.float64)

    rows = []
    for step, date in enumerate(trading_index):
        history = returns.loc[: trading_index[step - 1]] if step > 0 else returns.iloc[0:0]
        target = strategy(step, trading_index[: step + 1], weights, history)
        if target is None:
            target = weights
        asset_returns = returns.loc[date].to_numpy(dtype=np.float64)
        result = rebalance_and_accrue(
            prev_weights=weights,
            target_weights=np.asarray(target, dtype=np.float64),
            asset_returns=asset_returns,
            rf_daily=float(rf_values[step]),
            cost_rate=cost_rate,
        )
        rows.append(
            {
                "date": date,
                "gross_return": result.gross_return,
                "net_return": result.net_return,
                "cost": result.cost,
                "turnover": result.turnover,
            }
        )
        weights = result.drifted_weights.astype(np.float64)

    return pd.DataFrame(rows).set_index("date")


def equal_weight_risky(n_risky: int, rebalance_every: int) -> StrategyFn:
    """100%-invested equal weight across risky assets (cash excluded), periodic rebalance."""
    target = np.zeros(n_risky + 1, dtype=np.float64)
    target[:-1] = 1.0 / n_risky

    def strategy(step: int, dates: pd.Index, weights: np.ndarray, history: pd.DataFrame) -> np.ndarray | None:
        if step % rebalance_every == 0:
            return target
        return None

    return strategy


def equal_weight_buy_hold(n_risky: int) -> StrategyFn:
    """Buy equal weight once, then let holdings drift."""
    target = np.zeros(n_risky + 1, dtype=np.float64)
    target[:-1] = 1.0 / n_risky

    def strategy(step: int, dates: pd.Index, weights: np.ndarray, history: pd.DataFrame) -> np.ndarray | None:
        return target if step == 0 else None

    return strategy


def random_policy(n_risky: int, seed: int) -> StrategyFn:
    rng = np.random.default_rng(seed)

    def strategy(step: int, dates: pd.Index, weights: np.ndarray, history: pd.DataFrame) -> np.ndarray | None:
        return normalize_weights(rng.normal(size=n_risky + 1)).astype(np.float64)

    return strategy


def default_strategies(n_risky: int, rebalance_every: int, seed: int) -> dict[str, StrategyFn]:
    return {
        "equal_weight_rebalanced": equal_weight_risky(n_risky, rebalance_every),
        "equal_weight_buy_hold": equal_weight_buy_hold(n_risky),
        "random_policy": random_policy(n_risky, seed),
    }


def run_benchmark_suite(
    returns: pd.DataFrame,
    trading_index: pd.Index,
    cost_rate: float,
    rf_daily: pd.Series | float = 0.0,
    rebalance_frequency: int = 21,
    seed: int = 7,
    strategies: dict[str, StrategyFn] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, pd.DataFrame]]:
    """Run all benchmark strategies; returns (metrics by name, timeseries by name)."""
    n_risky = returns.shape[1]
    if strategies is None:
        strategies = default_strategies(n_risky, rebalance_frequency, seed)

    metrics: dict[str, dict[str, float]] = {}
    timeseries: dict[str, pd.DataFrame] = {}
    for name, strategy in strategies.items():
        frame = simulate_strategy(returns, trading_index, strategy, cost_rate=cost_rate, rf_daily=rf_daily)
        metrics[name] = compute_metrics(frame["net_return"].to_numpy(), frame["turnover"].to_numpy())
        timeseries[name] = frame
    return metrics, timeseries
