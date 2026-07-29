"""Pydantic config schema: validates hand-written YAML and centralizes defaults.

``load_config`` pipes raw YAML through :func:`validate_config`, which returns a
plain nested dict (``model_dump()``), so the rest of the codebase keeps
ordinary dict access. ``extra="forbid"`` turns config typos into errors.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExperimentConfig(_StrictModel):
    name: str = "experiment"
    output_dir: str = "runs"
    seed: int = 7
    exact_output_dir: bool = False


class RegimeConfig(_StrictModel):
    """Two-state Markov regime switching for the synthetic generator."""

    stay_prob: list[float] = Field(default=[0.98, 0.95], min_length=2, max_length=2)
    drift_multiplier: list[float] = Field(default=[1.0, -0.5], min_length=2, max_length=2)
    vol_multiplier: list[float] = Field(default=[1.0, 2.0], min_length=2, max_length=2)


class SyntheticConfig(_StrictModel):
    periods: int = 1500
    annual_drift: list[float] | None = None
    annual_volatility: list[float] | None = None
    start_price: float = 100.0
    correlation: float | list[list[float]] | None = None
    regimes: RegimeConfig | None = None


class CsvConfig(_StrictModel):
    path: str | None = None
    files: dict[str, str] | None = None
    date_column: str = "Date"
    close_column: str = "Close"


class WalkForwardConfig(_StrictModel):
    test_years: list[int]
    val_months: int = 12
    train_start: str | None = None
    embargo_days: int = 0


class DataConfig(_StrictModel):
    provider: Literal["synthetic", "yahoo", "csv", "vendored"] = "synthetic"
    cache_dir: str = "data/cache"
    vendored_dir: str = "data/vendored"
    start_date: str = "2010-01-01"
    end_date: str = "2024-12-31"
    tickers: list[str] = Field(default=["SPY", "QQQ", "TLT", "GLD"], min_length=1)
    train_ratio: float = Field(default=0.7, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    normalize_features: bool = True
    feature_set: Literal["basic", "rich"] = "basic"
    include_aux_features: bool = False
    synthetic: SyntheticConfig = SyntheticConfig()
    csv: CsvConfig | None = None
    walk_forward: WalkForwardConfig | None = None
    fold_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_ratios(self) -> DataConfig:
        if self.train_ratio + self.val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio must be < 1.0 so a test split remains")
        return self


class EnvironmentConfig(_StrictModel):
    window_size: int = Field(default=20, ge=1)
    transaction_cost: float = Field(default=0.001, ge=0.0)
    reward_scale: float = 100.0
    reward_mode: Literal["log_return", "excess_equal_weight"] = "log_return"
    drawdown_penalty: float = Field(default=0.0, ge=0.0)
    risk_penalty_lambda: float = Field(default=0.0, ge=0.0)
    cov_window: int = Field(default=63, ge=2)
    action_blend: float = Field(default=1.0, gt=0.0, le=1.0)
    max_risky_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    turnover_cap: float | None = Field(default=None, gt=0.0)
    cash_rate_annual: float = 0.0
    random_start: bool = False
    episode_length: int | None = Field(default=None, ge=2)
    initial_cash: float = Field(default=1.0, gt=0.0)


class AgentConfig(_StrictModel):
    policy_type: Literal["gaussian_softmax", "dirichlet"] = "gaussian_softmax"
    critic_type: Literal["twin_q", "tqc"] = "twin_q"
    hidden_dim: int = Field(default=128, ge=1)
    n_critics: int = Field(default=2, ge=1)
    n_quantiles: int = Field(default=25, ge=1)
    drop_per_critic: int = Field(default=2, ge=0)
    layer_norm: bool = False
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    min_concentration: float = Field(default=1.0, gt=0.0)
    max_concentration: float = Field(default=1.0e4, gt=0.0)
    gamma: float = Field(default=0.99, gt=0.0, le=1.0)
    tau: float = Field(default=0.005, gt=0.0, le=1.0)
    actor_lr: float = Field(default=3.0e-4, gt=0.0)
    critic_lr: float = Field(default=3.0e-4, gt=0.0)
    alpha_lr: float = Field(default=3.0e-4, gt=0.0)
    alpha: float = Field(default=0.2, ge=0.0)
    batch_size: int = Field(default=64, ge=1)
    replay_size: int = Field(default=100_000, ge=1)
    warmup_steps: int = Field(default=256, ge=0)
    updates_per_step: int = Field(default=1, ge=0)
    max_grad_norm: float = Field(default=10.0, gt=0.0)
    entropy_tuning: bool = True
    target_entropy_scale: float = 1.0
    target_entropy_offset: float = 1.0

    @model_validator(mode="after")
    def _check_alpha(self) -> AgentConfig:
        if self.entropy_tuning and self.alpha <= 0.0:
            raise ValueError("agent.alpha must be > 0 when entropy_tuning is enabled (it is the initial temperature)")
        if self.drop_per_critic >= self.n_quantiles:
            raise ValueError("agent.drop_per_critic must be < agent.n_quantiles")
        if self.min_concentration > self.max_concentration:
            raise ValueError("agent.min_concentration must be <= agent.max_concentration")
        return self


class TrainingConfig(_StrictModel):
    episodes: int = Field(default=20, ge=1)
    max_steps_per_episode: int = Field(default=512, ge=1)
    eval_every: int = Field(default=1, ge=1)
    checkpoint_every: int = Field(default=1, ge=1)
    device: str = "cpu"
    tensorboard: bool = True
    selection_metric: str = "sharpe"


class BenchmarksConfig(_StrictModel):
    periodic_rebalance_frequency: int = Field(default=21, ge=1)
    strategies: list[str] | None = None


class RootConfig(_StrictModel):
    experiment: ExperimentConfig = ExperimentConfig()
    data: DataConfig = DataConfig()
    environment: EnvironmentConfig = EnvironmentConfig()
    agent: AgentConfig = AgentConfig()
    training: TrainingConfig = TrainingConfig()
    benchmarks: BenchmarksConfig = BenchmarksConfig()


def validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate a raw config mapping and return it as a plain dict with defaults filled."""
    return RootConfig.model_validate(raw).model_dump()
