import numpy as np
import pytest

from maxent_portfolio.metrics import compute_metrics, information_ratio


def test_compute_metrics_returns_expected_keys():
    metrics = compute_metrics(np.array([0.01, -0.005, 0.002]), np.array([0.0, 0.1, 0.05]))

    assert set(metrics) == {
        "cumulative_return",
        "annualized_return",
        "volatility",
        "sharpe",
        "sortino",
        "calmar",
        "max_drawdown",
        "cvar_5",
        "hit_rate",
        "turnover",
        "annual_turnover",
    }
    assert metrics["turnover"] > 0.0
    assert metrics["annual_turnover"] == pytest.approx(metrics["turnover"] * 252)


def test_cost_drag_requires_gross_series():
    net = np.array([0.009, 0.004, 0.001])
    gross = np.array([0.01, 0.005, 0.002])
    metrics = compute_metrics(net, gross_returns=gross)
    assert metrics["cost_drag"] > 0.0


def test_downside_metrics_have_expected_signs():
    returns = np.array([0.02, -0.03, 0.01, -0.01, 0.015, -0.02])
    metrics = compute_metrics(returns)
    assert metrics["cvar_5"] <= min(returns) + 1e-9
    assert 0.0 <= metrics["hit_rate"] <= 1.0
    assert metrics["max_drawdown"] < 0.0
    # sortino uses downside deviation only, so it differs from sharpe on skewed series
    assert metrics["sortino"] != metrics["sharpe"]


def test_information_ratio_positive_for_consistent_outperformance():
    rng = np.random.default_rng(0)
    benchmark = rng.normal(0.0002, 0.01, 500)
    portfolio = benchmark + 0.0005
    assert information_ratio(portfolio, benchmark) > 5.0
