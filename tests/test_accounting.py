import numpy as np

from maxent_portfolio.accounting import apply_turnover_cap, rebalance_and_accrue


def test_rebalance_and_accrue_hand_computed_example():
    prev = np.array([0.3, 0.2, 0.5])
    target = np.array([0.5, 0.3, 0.2])
    asset_returns = np.array([0.10, -0.05])
    result = rebalance_and_accrue(prev, target, asset_returns, rf_daily=0.01, cost_rate=0.001)

    assert np.isclose(result.turnover, 0.6)
    assert np.isclose(result.cost, 0.0006)
    gross = 0.5 * 0.10 + 0.3 * (-0.05) + 0.2 * 0.01
    assert np.isclose(result.gross_return, gross)
    assert np.isclose(result.net_return, (1 - 0.0006) * (1 + gross) - 1)
    expected_drift = np.array([0.5 * 1.10, 0.3 * 0.95, 0.2 * 1.01]) / (1 + gross)
    assert np.allclose(result.drifted_weights, expected_drift, atol=1e-7)
    assert np.isclose(result.drifted_weights.sum(), 1.0, atol=1e-6)


def test_no_trade_incurs_no_cost_and_drifts():
    prev = np.array([0.5, 0.5, 0.0])
    result = rebalance_and_accrue(prev, prev, np.array([0.02, -0.01]), rf_daily=0.0, cost_rate=0.01)
    assert result.turnover == 0.0
    assert result.cost == 0.0
    assert np.isclose(result.gross_return, 0.005)
    # winner's share grows, loser's shrinks
    assert result.drifted_weights[0] > 0.5
    assert result.drifted_weights[1] < 0.5


def test_all_cash_accrues_risk_free_rate():
    prev = np.array([0.0, 0.0, 1.0])
    result = rebalance_and_accrue(prev, prev, np.array([0.05, -0.05]), rf_daily=0.0002, cost_rate=0.001)
    assert np.isclose(result.gross_return, 0.0002)
    assert np.isclose(result.net_return, 0.0002)


def test_turnover_cap_limits_trade_and_stays_on_simplex():
    prev = np.array([0.0, 0.0, 1.0])
    target = np.array([0.6, 0.4, 0.0])
    capped = apply_turnover_cap(prev, target, turnover_cap=0.5)
    assert np.isclose(np.abs(capped - prev).sum(), 0.5)
    assert np.isclose(capped.sum(), 1.0)
    assert np.all(capped >= 0.0)

    result = rebalance_and_accrue(prev, target, np.array([0.0, 0.0]), rf_daily=0.0, cost_rate=0.0, turnover_cap=0.5)
    assert np.isclose(result.turnover, 0.5)


def test_cost_reduces_net_below_gross():
    prev = np.array([0.0, 0.0, 1.0])
    target = np.array([0.5, 0.5, 0.0])
    with_cost = rebalance_and_accrue(prev, target, np.array([0.01, 0.01]), rf_daily=0.0, cost_rate=0.001)
    without_cost = rebalance_and_accrue(prev, target, np.array([0.01, 0.01]), rf_daily=0.0, cost_rate=0.0)
    assert with_cost.net_return < without_cost.net_return
    assert np.isclose(with_cost.gross_return, without_cost.gross_return)
