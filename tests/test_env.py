import numpy as np

from maxent_portfolio.data import engineer_features, split_index
from maxent_portfolio.env import PortfolioEnv, apply_risk_budget, normalize_weights


def test_normalize_weights_sums_to_one():
    weights = normalize_weights(np.array([0.1, -0.2, 1.2, 0.0], dtype=np.float32))
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0.0)


def test_normalize_weights_preserves_valid_simplex_action():
    action = np.array([0.2, 0.3, 0.1, 0.4], dtype=np.float32)
    weights = normalize_weights(action)
    assert np.allclose(weights, action)


def test_apply_risk_budget_moves_excess_to_cash():
    weights = apply_risk_budget(np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32), max_risky_weight=0.5)
    assert np.isclose(weights[:-1].sum(), 0.5)
    assert np.isclose(weights[-1], 0.5)


def test_environment_step_preserves_weight_simplex(sample_prices):
    features, returns = engineer_features(sample_prices)
    splits = split_index(features.index, 0.6, 0.2)
    env = PortfolioEnv(
        features=features,
        returns=returns,
        tickers=list(sample_prices.columns),
        split_index=splits["train"],
        window_size=5,
        transaction_cost=0.001,
        risk_penalty=0.0,
        reward_scale=100.0,
        seed=7,
    )

    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape
    assert info["portfolio_value"] == 1.0

    next_obs, reward, terminated, truncated, step_info = env.step(np.array([0.1, 0.2, -0.1, 0.0], dtype=np.float32))

    assert next_obs.shape == env.observation_space.shape
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert np.isclose(step_info["weights"].sum(), 1.0)


def test_action_blend_reduces_turnover_from_cash(sample_prices):
    features, returns = engineer_features(sample_prices)
    splits = split_index(features.index, 0.6, 0.2)
    env = PortfolioEnv(
        features=features,
        returns=returns,
        tickers=list(sample_prices.columns),
        split_index=splits["train"],
        window_size=5,
        transaction_cost=0.001,
        risk_penalty=0.0,
        action_blend=0.5,
        seed=7,
    )

    env.reset()
    _, _, _, _, info = env.step(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    assert info["turnover"] < 2.0


def test_excess_equal_weight_reward_mode_penalizes_underperformance(sample_prices):
    features, returns = engineer_features(sample_prices)
    splits = split_index(features.index, 0.6, 0.2)
    env = PortfolioEnv(
        features=features,
        returns=returns,
        tickers=list(sample_prices.columns),
        split_index=splits["train"],
        window_size=5,
        transaction_cost=0.0,
        risk_penalty=0.0,
        reward_mode="excess_equal_weight",
        seed=7,
    )

    env.reset()
    _, reward, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))

    assert reward < 0.0
