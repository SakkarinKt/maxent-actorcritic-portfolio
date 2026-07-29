import numpy as np
import pandas as pd

from maxent_portfolio.benchmarks import equal_weight_risky, run_benchmark_suite, simulate_strategy


def _trending_returns(periods: int = 60) -> pd.DataFrame:
    index = pd.date_range("2021-01-01", periods=periods, freq="B")
    return pd.DataFrame(
        {
            "UP": np.full(periods, 0.01),
            "FLAT": np.zeros(periods),
        },
        index=index,
    )


def test_buy_hold_and_rebalanced_diverge_on_trending_data():
    returns = _trending_returns()
    metrics, timeseries = run_benchmark_suite(
        returns, trading_index=returns.index, cost_rate=0.0, rebalance_frequency=5, seed=1
    )
    buy_hold = timeseries["equal_weight_buy_hold"]["net_return"].to_numpy()
    rebalanced = timeseries["equal_weight_rebalanced"]["net_return"].to_numpy()
    assert not np.allclose(buy_hold, rebalanced)
    # buy & hold drifts toward the winner, so it compounds faster here
    assert (
        metrics["equal_weight_buy_hold"]["cumulative_return"] > metrics["equal_weight_rebalanced"]["cumulative_return"]
    )


def test_buy_hold_trades_only_once_rebalanced_pays_turnover():
    returns = _trending_returns()
    _, timeseries = run_benchmark_suite(
        returns, trading_index=returns.index, cost_rate=0.001, rebalance_frequency=5, seed=1
    )
    buy_hold_turnover = timeseries["equal_weight_buy_hold"]["turnover"].to_numpy()
    rebalanced_turnover = timeseries["equal_weight_rebalanced"]["turnover"].to_numpy()
    assert buy_hold_turnover[0] > 0.0
    assert np.allclose(buy_hold_turnover[1:], 0.0)
    # periodic rebalancing back from drifted weights costs turnover
    assert rebalanced_turnover[5:].max() > 0.0


def test_equal_weight_excludes_cash():
    returns = _trending_returns()
    frame = simulate_strategy(
        returns,
        trading_index=returns.index,
        strategy=equal_weight_risky(n_risky=2, rebalance_every=1),
        cost_rate=0.0,
    )
    # fully invested: first-day gross equals the mean of risky returns, no cash drag
    assert np.isclose(frame["gross_return"].iloc[0], 0.005)


def test_costs_reduce_net_performance():
    returns = _trending_returns()
    costless, _ = run_benchmark_suite(returns, trading_index=returns.index, cost_rate=0.0, seed=1)
    costly, _ = run_benchmark_suite(returns, trading_index=returns.index, cost_rate=0.005, seed=1)
    assert (
        costly["equal_weight_rebalanced"]["cumulative_return"]
        < costless["equal_weight_rebalanced"]["cumulative_return"]
    )


def test_benchmarks_share_exact_trading_dates():
    returns = _trending_returns()
    subset = returns.index[10:40]
    _, timeseries = run_benchmark_suite(returns, trading_index=subset, cost_rate=0.001, seed=1)
    for frame in timeseries.values():
        assert frame.index.equals(subset)
