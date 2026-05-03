import numpy as np

from maxent_portfolio.metrics import compute_metrics


def test_compute_metrics_returns_expected_keys():
    metrics = compute_metrics(np.array([0.01, -0.005, 0.002]), np.array([0.0, 0.1, 0.05]))

    assert set(metrics) == {
        "cumulative_return",
        "annualized_return",
        "volatility",
        "sharpe",
        "max_drawdown",
        "turnover",
    }
    assert metrics["turnover"] > 0.0
