"""Statistical machinery for performance claims: bootstrap CIs, PSR, paired deltas.

Pure numpy + math (no scipy). Daily return series in, distributions of
annualized statistics out.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def annualized_sharpe(returns: np.ndarray, periods_per_year: int = 252) -> float:
    returns = np.asarray(returns, dtype=np.float64)
    return float(np.mean(returns) / (np.std(returns) + 1e-12) * np.sqrt(periods_per_year))


def annualized_return(returns: np.ndarray, periods_per_year: int = 252) -> float:
    returns = np.asarray(returns, dtype=np.float64)
    cumulative = float(np.prod(1.0 + returns) - 1.0)
    return float((1.0 + cumulative) ** (periods_per_year / max(1, returns.size)) - 1.0)


def stationary_block_indices(rng: np.random.Generator, n: int, mean_block: float) -> np.ndarray:
    """Politis-Romano stationary bootstrap: geometric block lengths, wrapped indexing."""
    p = 1.0 / mean_block
    indices = np.empty(n, dtype=np.int64)
    position = 0
    while position < n:
        start = int(rng.integers(0, n))
        length = 1 + int(rng.geometric(p))
        for offset in range(min(length, n - position)):
            indices[position + offset] = (start + offset) % n
        position += length
    return indices


def block_bootstrap_ci(
    returns: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    mean_block: float = 10.0,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile CI of a statistic under the stationary block bootstrap."""
    returns = np.asarray(returns, dtype=np.float64)
    if returns.size < 3:
        raise ValueError("Need at least 3 observations to bootstrap")
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot)
    for b in range(n_boot):
        samples[b] = statistic(returns[stationary_block_indices(rng, returns.size, mean_block)])
    lower = (1.0 - ci) / 2.0
    return float(np.quantile(samples, lower)), float(np.quantile(samples, 1.0 - lower))


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def probabilistic_sharpe_ratio(returns: np.ndarray, benchmark_sharpe_annual: float = 0.0) -> float:
    """PSR (Bailey & Lopez de Prado): P(true SR > benchmark), skew/kurtosis-corrected.

    Computed on the per-period (daily) Sharpe scale; ``benchmark_sharpe_annual``
    is converted from annualized units.
    """
    returns = np.asarray(returns, dtype=np.float64)
    n = returns.size
    if n < 3:
        raise ValueError("Need at least 3 observations for PSR")
    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=1))
    if std <= 0.0:
        return 1.0 if mean > benchmark_sharpe_annual / math.sqrt(252.0) else 0.0
    sr_daily = mean / std
    centered = (returns - mean) / std
    skew = float(np.mean(centered**3))
    kurtosis = float(np.mean(centered**4))
    sr_benchmark_daily = benchmark_sharpe_annual / math.sqrt(252.0)
    denominator = math.sqrt(max(1e-12, 1.0 - skew * sr_daily + (kurtosis - 1.0) / 4.0 * sr_daily**2))
    z = (sr_daily - sr_benchmark_daily) * math.sqrt(n - 1.0) / denominator
    return _normal_cdf(z)


def paired_bootstrap_delta_ci(
    deltas: np.ndarray,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile CI of the mean of paired per-unit deltas (e.g. fold x seed ΔSharpe)."""
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.size < 2:
        raise ValueError("Need at least 2 paired deltas")
    rng = np.random.default_rng(seed)
    resampled = rng.choice(deltas, size=(n_boot, deltas.size), replace=True).mean(axis=1)
    lower = (1.0 - ci) / 2.0
    return {
        "mean": float(deltas.mean()),
        "ci_low": float(np.quantile(resampled, lower)),
        "ci_high": float(np.quantile(resampled, 1.0 - lower)),
        "n_pairs": int(deltas.size),
        "prob_positive": float(np.mean(resampled > 0.0)),
    }
