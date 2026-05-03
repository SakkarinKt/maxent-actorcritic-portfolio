from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - exercised when dependency missing
    gym = None

    class _Box:
        def __init__(self, low, high, shape, dtype):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

    class _Env:
        pass

    class _Spaces:
        Box = _Box

    spaces = _Spaces()

    class _GymFallback:
        Env = _Env

    gym = _GymFallback()


@dataclass
class PortfolioStep:
    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: Dict


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        features: pd.DataFrame,
        returns: pd.DataFrame,
        tickers: list[str],
        split_index: pd.Index,
        window_size: int,
        transaction_cost: float,
        risk_penalty: float,
        reward_scale: float = 1.0,
        reward_mode: str = "log_return",
        drawdown_penalty: float = 0.0,
        action_blend: float = 1.0,
        max_risky_weight: float = 1.0,
        initial_cash: float = 1.0,
        seed: int = 7,
    ) -> None:
        super().__init__()
        self.features = features.loc[split_index]
        self.returns = returns.loc[split_index, tickers]
        self.tickers = tickers
        self.n_assets = len(tickers) + 1  # cash bucket
        self.window_size = window_size
        self.transaction_cost = transaction_cost
        self.risk_penalty = risk_penalty
        self.reward_scale = reward_scale
        self.reward_mode = reward_mode
        self.drawdown_penalty = drawdown_penalty
        self.action_blend = action_blend
        self.max_risky_weight = max_risky_weight
        self.initial_cash = initial_cash
        self.random_state = np.random.default_rng(seed)

        if len(self.features) <= self.window_size + 1:
            raise ValueError("Split is too small for the requested observation window")

        obs_dim = self.window_size * self.features.shape[1] + self.n_assets
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32)

        self.current_step = 0
        self.portfolio_value = self.initial_cash
        self.peak_portfolio_value = self.initial_cash
        self.weights = np.zeros(self.n_assets, dtype=np.float32)
        self.weights[-1] = 1.0
        self.history: list[Dict] = []

    def reset(self, *, seed: int | None = None, options: Dict | None = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            self.random_state = np.random.default_rng(seed)
        self.current_step = self.window_size
        self.portfolio_value = self.initial_cash
        self.peak_portfolio_value = self.initial_cash
        self.weights = np.zeros(self.n_assets, dtype=np.float32)
        self.weights[-1] = 1.0
        self.history = []
        return self._get_observation(), self._info(0.0, 0.0, 0.0)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        target_weights = normalize_weights(action)
        target_weights = apply_risk_budget(target_weights, self.max_risky_weight)
        if self.action_blend < 1.0:
            target_weights = normalize_weights(
                self.action_blend * target_weights + (1.0 - self.action_blend) * self.weights
            )
            target_weights = apply_risk_budget(target_weights, self.max_risky_weight)
        turnover = float(np.abs(target_weights - self.weights).sum())
        trading_cost = self.transaction_cost * turnover

        asset_returns = self.returns.iloc[self.current_step].to_numpy(dtype=np.float32)
        portfolio_return = float(np.dot(target_weights[:-1], asset_returns))
        net_return = portfolio_return - trading_cost
        reward = np.log(max(1e-8, 1.0 + net_return))
        if self.reward_mode == "excess_equal_weight":
            benchmark_return = float(np.mean(asset_returns))
            reward -= np.log(max(1e-8, 1.0 + benchmark_return))
        elif self.reward_mode != "log_return":
            raise ValueError(f"Unsupported reward mode: {self.reward_mode}")
        if self.risk_penalty:
            reward -= self.risk_penalty * float(np.std(asset_returns))

        self.portfolio_value *= float(1.0 + net_return)
        self.peak_portfolio_value = max(self.peak_portfolio_value, self.portfolio_value)
        drawdown = min(0.0, self.portfolio_value / max(self.peak_portfolio_value, 1e-8) - 1.0)
        if self.drawdown_penalty:
            reward -= self.drawdown_penalty * abs(drawdown)
        reward *= self.reward_scale
        self.weights = target_weights
        self.current_step += 1

        terminated = self.current_step >= len(self.features)
        truncated = False
        info = self._info(portfolio_return, trading_cost, turnover)
        self.history.append(info)
        observation = self._get_observation() if not terminated else self.observation_space.low.astype(np.float32)
        return observation, float(reward), terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        window = self.features.iloc[self.current_step - self.window_size : self.current_step].to_numpy(dtype=np.float32)
        return np.concatenate([window.reshape(-1), self.weights.astype(np.float32)], axis=0)

    def _info(self, portfolio_return: float, trading_cost: float, turnover: float) -> Dict:
        return {
            "portfolio_value": float(self.portfolio_value),
            "portfolio_return": float(portfolio_return),
            "trading_cost": float(trading_cost),
            "turnover": float(turnover),
            "drawdown": float(min(0.0, self.portfolio_value / max(self.peak_portfolio_value, 1e-8) - 1.0)),
            "weights": self.weights.copy(),
        }


def normalize_weights(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if np.all(action >= 0.0) and np.isclose(action.sum(), 1.0, atol=1e-5):
        return action.astype(np.float32)
    shifted = action - np.max(action)
    exp_action = np.exp(shifted)
    weights = exp_action / np.clip(exp_action.sum(), a_min=1e-8, a_max=None)
    return weights.astype(np.float32)


def apply_risk_budget(weights: np.ndarray, max_risky_weight: float) -> np.ndarray:
    if max_risky_weight >= 1.0:
        return weights.astype(np.float32)
    if max_risky_weight <= 0.0:
        budgeted = np.zeros_like(weights, dtype=np.float32)
        budgeted[-1] = 1.0
        return budgeted

    budgeted = weights.astype(np.float32).copy()
    risky_weight = float(budgeted[:-1].sum())
    if risky_weight > max_risky_weight:
        budgeted[:-1] *= max_risky_weight / max(risky_weight, 1e-8)
        budgeted[-1] = 1.0 - float(budgeted[:-1].sum())
    return budgeted.astype(np.float32)
