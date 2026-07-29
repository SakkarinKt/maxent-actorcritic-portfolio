import numpy as np

from maxent_portfolio.data import engineer_features, split_index
from maxent_portfolio.env import PortfolioEnv, apply_risk_budget, normalize_weights


def _make_env(sample_prices, split="train", **overrides):
    features, returns = engineer_features(sample_prices)
    splits = split_index(features.index, 0.6, 0.2)
    kwargs = dict(
        features=features,
        returns=returns,
        tickers=list(sample_prices.columns),
        trading_index=splits[split],
        window_size=5,
        transaction_cost=0.001,
        reward_scale=100.0,
        seed=7,
    )
    kwargs.update(overrides)
    return PortfolioEnv(**kwargs), splits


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
    env, _ = _make_env(sample_prices)
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape
    assert info["portfolio_value"] == 1.0

    next_obs, reward, terminated, truncated, step_info = env.step(np.array([0.1, 0.2, -0.1, 0.0], dtype=np.float32))
    assert next_obs.shape == env.observation_space.shape
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert np.isclose(step_info["weights"].sum(), 1.0)


def test_info_reports_net_and_gross_returns(sample_prices):
    env, _ = _make_env(sample_prices)
    env.reset()
    _, _, _, _, info = env.step(np.array([0.4, 0.4, 0.1, 0.1], dtype=np.float32))
    assert info["turnover"] > 0.0
    assert info["cost"] > 0.0
    assert info["net_return"] < info["gross_return"]


def test_terminal_observation_is_finite(sample_prices):
    env, _ = _make_env(sample_prices)
    obs, _ = env.reset()
    terminated = False
    action = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    while not terminated:
        obs, _, terminated, truncated, _ = env.step(action)
        assert np.isfinite(obs).all()
    assert terminated


def test_holding_drifted_weights_incurs_zero_turnover(sample_prices):
    env, _ = _make_env(sample_prices)
    env.reset()
    env.step(np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32))
    drifted = env.weights.copy()
    _, _, _, _, info = env.step(drifted)
    assert np.isclose(info["turnover"], 0.0, atol=1e-6)
    assert np.isclose(info["cost"], 0.0, atol=1e-8)


def test_validation_env_trades_every_split_date(sample_prices):
    env, splits = _make_env(sample_prices, split="val")
    assert env.n_steps == len(splits["val"])
    assert env.trading_dates.equals(splits["val"])
    # the first observation reaches back into the train split (past data only)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape


def test_random_starts_vary_and_are_seed_reproducible(sample_prices):
    env, _ = _make_env(sample_prices, random_start=True, episode_length=10)
    starts = set()
    for seed in range(6):
        env.reset(seed=seed)
        starts.add(env._cursor)
    assert len(starts) > 1

    env.reset(seed=3)
    first = env._cursor
    env.reset(seed=3)
    assert env._cursor == first


def test_episode_length_truncates_not_terminates(sample_prices):
    env, _ = _make_env(sample_prices, episode_length=4)
    env.reset()
    action = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(action)
        assert not terminated
        assert not truncated
    _, _, terminated, truncated, _ = env.step(action)
    assert not terminated
    assert truncated


def test_excess_equal_weight_reward_mode_penalizes_underperformance(sample_prices):
    env, _ = _make_env(sample_prices, transaction_cost=0.0, reward_mode="excess_equal_weight", reward_scale=1.0)
    env.reset()
    _, reward, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    assert reward < 0.0


def test_portfolio_risk_penalty_depends_on_weights(sample_prices):
    env, _ = _make_env(
        sample_prices,
        transaction_cost=0.0,
        reward_scale=1.0,
        risk_penalty_lambda=1000.0,
        cov_window=10,
    )
    env.reset()
    _, risky_reward, _, _, _ = env.step(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    env.reset()
    _, cash_reward, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    # all-cash carries no covariance penalty; concentrated risky weight does
    assert risky_reward != cash_reward
