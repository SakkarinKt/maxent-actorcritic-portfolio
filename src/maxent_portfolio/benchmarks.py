from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .env import normalize_weights
from .metrics import compute_metrics


def run_benchmark_suite(returns: pd.DataFrame, rebalance_frequency: int = 5, seed: int = 7) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    n_assets = returns.shape[1] + 1
    equal_weights = np.ones(n_assets, dtype=np.float32) / n_assets

    buy_hold_returns, buy_hold_turnover = _simulate_fixed_weights(returns, equal_weights, rebalance_every=None)
    periodic_returns, periodic_turnover = _simulate_fixed_weights(returns, equal_weights, rebalance_every=rebalance_frequency)
    random_weights = np.stack([normalize_weights(rng.normal(size=n_assets)) for _ in range(len(returns))])
    random_returns = np.sum(random_weights[:, :-1] * returns.to_numpy(dtype=np.float32), axis=1)
    random_turnover = np.abs(np.diff(random_weights, axis=0)).sum(axis=1)
    random_turnover = np.concatenate([[0.0], random_turnover])

    return {
        "buy_and_hold_equal_weight": compute_metrics(buy_hold_returns, buy_hold_turnover),
        "periodic_rebalance_equal_weight": compute_metrics(periodic_returns, periodic_turnover),
        "random_policy": compute_metrics(random_returns, random_turnover),
    }


def _simulate_fixed_weights(
    returns: pd.DataFrame,
    target_weights: np.ndarray,
    rebalance_every: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    current_weights = target_weights.copy()
    all_returns = []
    all_turnover = []

    for step, asset_returns in enumerate(returns.to_numpy(dtype=np.float32)):
        if rebalance_every is not None and step % rebalance_every == 0:
            turnover = np.abs(target_weights - current_weights).sum()
            current_weights = target_weights.copy()
        else:
            turnover = 0.0

        period_return = float(np.dot(current_weights[:-1], asset_returns))
        all_returns.append(period_return)
        all_turnover.append(turnover)

    return np.asarray(all_returns), np.asarray(all_turnover)
