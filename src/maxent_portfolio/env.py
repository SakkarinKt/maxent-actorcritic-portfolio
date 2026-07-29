"""Daily portfolio-allocation environment with unified cost/drift accounting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .accounting import rebalance_and_accrue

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
    info: dict


class PortfolioEnv(gym.Env):
    """Long-only allocation over ``tickers`` plus a cash bucket (last weight).

    The env receives the FULL feature/return frames plus the ``trading_index``
    of the dates it should trade. Observation windows may look back across the
    split boundary (strictly past data), so validation/test envs trade every
    date of their split and share those exact dates with the benchmarks.
    Trading dates whose position lacks ``window_size`` rows of history are
    dropped (this only affects the earliest dates of the full frame).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        features: pd.DataFrame,
        returns: pd.DataFrame,
        tickers: list[str],
        trading_index: pd.Index,
        window_size: int,
        transaction_cost: float,
        reward_scale: float = 1.0,
        reward_mode: str = "log_return",
        drawdown_penalty: float = 0.0,
        risk_penalty_lambda: float = 0.0,
        cov_window: int = 63,
        action_blend: float = 1.0,
        max_risky_weight: float = 1.0,
        turnover_cap: float | None = None,
        rf_daily: pd.Series | float = 0.0,
        random_start: bool = False,
        episode_length: int | None = None,
        initial_cash: float = 1.0,
        seed: int = 7,
    ) -> None:
        super().__init__()
        if reward_mode not in ("log_return", "excess_equal_weight"):
            raise ValueError(f"Unsupported reward mode: {reward_mode}")
        self.features = features
        self.returns = returns[tickers]
        self.tickers = tickers
        self.n_assets = len(tickers) + 1  # cash bucket
        self.window_size = window_size
        self.transaction_cost = transaction_cost
        self.reward_scale = reward_scale
        self.reward_mode = reward_mode
        self.drawdown_penalty = drawdown_penalty
        self.risk_penalty_lambda = risk_penalty_lambda
        self.cov_window = cov_window
        self.action_blend = action_blend
        self.max_risky_weight = max_risky_weight
        self.turnover_cap = turnover_cap
        self.random_start = random_start
        self.episode_length = episode_length
        self.initial_cash = initial_cash
        self._rng = np.random.default_rng(seed)

        positions = features.index.get_indexer(trading_index)
        if (positions < 0).any():
            raise ValueError("trading_index contains dates missing from the feature frame")
        self._positions = positions[positions >= window_size]
        if len(self._positions) < 2:
            raise ValueError("Split is too small for the requested observation window")

        if isinstance(rf_daily, pd.Series):
            self._rf = rf_daily.reindex(features.index).fillna(0.0).to_numpy(dtype=np.float64)
        else:
            self._rf = np.full(len(features), float(rf_daily), dtype=np.float64)

        self._cov = self._precompute_covariances() if risk_penalty_lambda > 0.0 else None

        obs_dim = self.window_size * self.features.shape[1] + self.n_assets
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32)

        self._cursor = 0
        self._episode_end = len(self._positions)
        self.portfolio_value = self.initial_cash
        self.peak_portfolio_value = self.initial_cash
        self.weights = self._all_cash()
        self.history: list[dict] = []

    def _all_cash(self) -> np.ndarray:
        weights = np.zeros(self.n_assets, dtype=np.float32)
        weights[-1] = 1.0
        return weights

    def _precompute_covariances(self) -> np.ndarray:
        """Rolling covariance of asset returns, lagged one day (uses data through t-1)."""
        rolling = self.returns.rolling(self.cov_window).cov()
        n_assets = len(self.tickers)
        cov = rolling.to_numpy(dtype=np.float64).reshape(len(self.returns), n_assets, n_assets)
        lagged = np.empty_like(cov)
        lagged[0] = np.nan
        lagged[1:] = cov[:-1]
        return np.nan_to_num(lagged, nan=0.0)

    @property
    def n_steps(self) -> int:
        return len(self._positions)

    @property
    def trading_dates(self) -> pd.Index:
        return self.features.index[self._positions]

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        n = len(self._positions)
        if self.random_start and self.episode_length is not None and self.episode_length < n:
            start = int(self._rng.integers(0, n - self.episode_length + 1))
        else:
            start = 0
        self._cursor = start
        length = self.episode_length if self.episode_length is not None else n
        self._episode_end = min(n, start + length)
        self.portfolio_value = self.initial_cash
        self.peak_portfolio_value = self.initial_cash
        self.weights = self._all_cash()
        self.history = []
        return self._get_observation(), self._info(step_result=None, date=None)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._cursor >= self._episode_end:
            raise RuntimeError("Cannot step a finished episode; call reset() first")
        position = self._positions[self._cursor]

        target_weights = normalize_weights(action)
        target_weights = apply_risk_budget(target_weights, self.max_risky_weight)
        if self.action_blend < 1.0:
            target_weights = normalize_weights(
                self.action_blend * target_weights + (1.0 - self.action_blend) * self.weights
            )
            target_weights = apply_risk_budget(target_weights, self.max_risky_weight)

        asset_returns = self.returns.iloc[position].to_numpy(dtype=np.float64)
        result = rebalance_and_accrue(
            prev_weights=self.weights,
            target_weights=target_weights,
            asset_returns=asset_returns,
            rf_daily=float(self._rf[position]),
            cost_rate=self.transaction_cost,
            turnover_cap=self.turnover_cap,
        )

        reward = float(np.log1p(max(-1.0 + 1e-8, result.net_return)))
        if self.reward_mode == "excess_equal_weight":
            benchmark_return = float(np.mean(asset_returns))
            reward -= float(np.log1p(max(-1.0 + 1e-8, benchmark_return)))
        if self.risk_penalty_lambda > 0.0 and self._cov is not None:
            risky = target_weights[:-1].astype(np.float64)
            annualized_variance = float(risky @ self._cov[position] @ risky) * 252.0
            reward -= self.risk_penalty_lambda * annualized_variance

        self.portfolio_value *= 1.0 + result.net_return
        self.peak_portfolio_value = max(self.peak_portfolio_value, self.portfolio_value)
        drawdown = min(0.0, self.portfolio_value / max(self.peak_portfolio_value, 1e-8) - 1.0)
        if self.drawdown_penalty:
            reward -= self.drawdown_penalty * abs(drawdown)
        reward *= self.reward_scale

        self.weights = result.drifted_weights
        date = self.features.index[position]
        self._cursor += 1

        terminated = self._cursor >= len(self._positions)
        truncated = not terminated and self._cursor >= self._episode_end
        info = self._info(step_result=result, date=date, target_weights=target_weights)
        self.history.append(info)
        return self._get_observation(), float(reward), terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        in_episode = self._cursor < len(self._positions)
        past_data_end = self._positions[self._cursor] if in_episode else self._positions[-1] + 1
        window = self.features.iloc[past_data_end - self.window_size : past_data_end].to_numpy(dtype=np.float32)
        return np.concatenate([window.reshape(-1), self.weights.astype(np.float32)], axis=0)

    def _info(self, step_result, date, target_weights: np.ndarray | None = None) -> dict:
        drawdown = min(0.0, self.portfolio_value / max(self.peak_portfolio_value, 1e-8) - 1.0)
        info = {
            "portfolio_value": float(self.portfolio_value),
            "drawdown": float(drawdown),
            "weights": (target_weights if target_weights is not None else self.weights).copy(),
            "weights_drifted": self.weights.copy(),
            "date": date,
        }
        if step_result is None:
            info.update({"gross_return": 0.0, "net_return": 0.0, "cost": 0.0, "turnover": 0.0})
        else:
            info.update(
                {
                    "gross_return": float(step_result.gross_return),
                    "net_return": float(step_result.net_return),
                    "cost": float(step_result.cost),
                    "turnover": float(step_result.turnover),
                }
            )
        return info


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
