import numpy as np
import pytest

from maxent_portfolio.stats import (
    annualized_sharpe,
    block_bootstrap_ci,
    paired_bootstrap_delta_ci,
    probabilistic_sharpe_ratio,
)


def test_block_bootstrap_ci_covers_truth_for_iid_returns():
    rng = np.random.default_rng(0)
    true_daily_sharpe = 0.08
    returns = rng.normal(true_daily_sharpe * 0.01, 0.01, size=2000)
    ci_low, ci_high = block_bootstrap_ci(returns, annualized_sharpe, n_boot=500, seed=1)
    true_annual = true_daily_sharpe * np.sqrt(252)
    assert ci_low < true_annual < ci_high
    assert ci_low < ci_high


def test_psr_is_exactly_half_against_own_sample_sharpe():
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0005, 0.01, size=5000)
    own_sharpe_annual = float(returns.mean() / returns.std(ddof=1)) * np.sqrt(252)
    psr = probabilistic_sharpe_ratio(returns, benchmark_sharpe_annual=own_sharpe_annual)
    assert psr == pytest.approx(0.5, abs=1e-9)


def test_psr_approaches_one_for_strong_edge():
    rng = np.random.default_rng(2)
    returns = rng.normal(0.002, 0.01, size=2000)  # daily SR 0.2 ~ annual 3.2
    assert probabilistic_sharpe_ratio(returns, benchmark_sharpe_annual=0.0) > 0.99


def test_psr_below_half_when_benchmark_beats_series():
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0001, 0.01, size=2000)
    assert probabilistic_sharpe_ratio(returns, benchmark_sharpe_annual=3.0) < 0.5


def test_paired_bootstrap_detects_consistent_advantage():
    rng = np.random.default_rng(4)
    deltas = rng.normal(0.5, 0.1, size=25)  # consistently positive
    result = paired_bootstrap_delta_ci(deltas, n_boot=2000, seed=5)
    assert result["ci_low"] > 0.0
    assert result["prob_positive"] > 0.99
    assert result["n_pairs"] == 25


def test_paired_bootstrap_straddles_zero_for_noise():
    rng = np.random.default_rng(6)
    deltas = rng.normal(0.0, 1.0, size=25)
    result = paired_bootstrap_delta_ci(deltas, n_boot=2000, seed=7)
    assert result["ci_low"] < 0.0 < result["ci_high"]


def test_bootstrap_requires_minimum_observations():
    with pytest.raises(ValueError):
        block_bootstrap_ci(np.array([0.01]), annualized_sharpe)
    with pytest.raises(ValueError):
        paired_bootstrap_delta_ci(np.array([0.1]))
