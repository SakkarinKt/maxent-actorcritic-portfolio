"""Phase 4 benchmark-registry tests: new strategies under the shared accountant."""

import numpy as np
import pandas as pd

from maxent_portfolio.benchmarks import (
    fixed_mix,
    inverse_volatility,
    naive_mean_variance,
    simulate_strategy,
    single_asset_buy_hold,
    time_series_momentum,
)

TICKERS = ["SPY", "TLT"]


def _returns(spy: float, tlt: float, periods: int = 200) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=periods, freq="B")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "SPY": spy + 0.001 * rng.standard_normal(periods),
            "TLT": tlt + 0.0005 * rng.standard_normal(periods),
        },
        index=index,
    )


def test_tsmom_goes_to_cash_in_downtrend():
    returns = _returns(spy=-0.01, tlt=-0.005)
    frame = simulate_strategy(
        returns,
        returns.index,
        time_series_momentum(n_risky=2, momentum_window=60, rebalance_every=5),
        cost_rate=0.0,
        rf_daily=0.0002,
    )
    # after the momentum window fills, the strategy holds cash and earns rf
    tail = frame["net_return"].iloc[80:]
    assert np.allclose(tail, 0.0002, atol=1e-6)


def test_inverse_volatility_tilts_to_low_vol_asset():
    index = pd.date_range("2020-01-01", periods=300, freq="B")
    rng = np.random.default_rng(1)
    returns = pd.DataFrame(
        {"VOLATILE": 0.03 * rng.standard_normal(300), "CALM": 0.005 * rng.standard_normal(300)},
        index=index,
    )
    frame_inverse = simulate_strategy(
        returns, returns.index, inverse_volatility(n_risky=2, vol_window=63, rebalance_every=21), cost_rate=0.0
    )
    # portfolio volatility must be far below the volatile asset's own vol
    assert frame_inverse["net_return"].std() < 0.015


def test_sixty_forty_reaches_target_weights():
    returns = _returns(spy=0.0004, tlt=0.0002)
    strategy = fixed_mix(TICKERS, {"SPY": 0.6, "TLT": 0.4}, rebalance_every=21)
    target = strategy(0, returns.index[:1], np.array([0.0, 0.0, 1.0]), returns.iloc[0:0])
    assert np.allclose(target, [0.6, 0.4, 0.0])
    frame = simulate_strategy(returns, returns.index, strategy, cost_rate=0.001)
    assert frame["turnover"].iloc[0] > 0.9  # initial buy-in from all-cash


def test_naive_mean_variance_is_long_only_and_capped():
    index = pd.date_range("2018-01-01", periods=600, freq="B")
    rng = np.random.default_rng(2)
    returns = pd.DataFrame(
        {
            "WINNER": 0.001 + 0.01 * rng.standard_normal(600),
            "LOSER": -0.001 + 0.01 * rng.standard_normal(600),
            "MEH": 0.0001 + 0.01 * rng.standard_normal(600),
        },
        index=index,
    )
    strategy = naive_mean_variance(n_risky=3, lookback=252, max_weight=0.4, rebalance_every=21)
    target = strategy(273, returns.index[:274], np.zeros(4), returns.iloc[:273])
    assert target is not None
    assert (target >= -1e-12).all()
    assert target[:-1].max() <= 0.4 + 1e-9
    assert np.isclose(target.sum(), 1.0)


def test_spy_buy_hold_matches_compounded_returns_net_of_entry():
    returns = _returns(spy=0.001, tlt=0.0)
    frame = simulate_strategy(returns, returns.index, single_asset_buy_hold(TICKERS, "SPY"), cost_rate=0.001)
    assert frame["turnover"].iloc[0] > 0.9
    assert np.allclose(frame["turnover"].iloc[1:], 0.0)
    expected_gross = (1.0 + returns["SPY"]).prod() - 1.0
    achieved_gross = (1.0 + frame["gross_return"]).prod() - 1.0
    assert np.isclose(achieved_gross, expected_gross, rtol=1e-9)
