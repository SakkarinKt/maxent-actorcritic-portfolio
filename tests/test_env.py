import numpy as np

from maxent_portfolio.data import engineer_features, split_index
from maxent_portfolio.env import PortfolioEnv, normalize_weights


def test_normalize_weights_sums_to_one():
    weights = normalize_weights(np.array([0.1, -0.2, 1.2, 0.0], dtype=np.float32))
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0.0)


def test_normalize_weights_preserves_valid_simplex_action():
    action = np.array([0.2, 0.3, 0.1, 0.4], dtype=np.float32)
    weights = normalize_weights(action)
    assert np.allclose(weights, action)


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
