from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from maxent_portfolio.schema import validate_config


def _mini_matrix_base_config(tmp_dir) -> dict:
    return {
        "experiment": {"name": "matrixbase", "output_dir": str(tmp_dir / "unused"), "seed": 7},
        "data": {
            "provider": "synthetic",
            "cache_dir": str(tmp_dir / "cache"),
            "start_date": "2020-01-01",
            "end_date": "2020-12-31",
            "tickers": ["SPY", "QQQ", "TLT"],
            "train_ratio": 0.6,
            "val_ratio": 0.2,
            "synthetic": {
                "periods": 220,
                "annual_drift": [0.08, 0.12, 0.04],
                "annual_volatility": [0.16, 0.22, 0.09],
                "start_price": 100.0,
                "correlation": 0.3,
            },
        },
        "environment": {"window_size": 5, "transaction_cost": 0.001, "initial_cash": 1.0},
        "agent": {
            "hidden_dim": 32,
            "batch_size": 8,
            "replay_size": 500,
            "warmup_steps": 8,
            "n_quantiles": 7,
            "n_critics": 2,
            "drop_per_critic": 1,
        },
        "training": {
            "episodes": 2,
            "max_steps_per_episode": 16,
            "device": "cpu",
            "tensorboard": False,
        },
    }


@pytest.fixture(scope="session")
def mini_matrix(tmp_path_factory):
    """Run a tiny 2-variant x 2-seed x 1-fold matrix once per test session."""
    from maxent_portfolio.runner import run_matrix

    tmp_dir = tmp_path_factory.mktemp("mini_matrix")
    base_path = tmp_dir / "base.yaml"
    base_path.write_text(yaml.safe_dump(_mini_matrix_base_config(tmp_dir)), encoding="utf-8")

    matrix = {
        "name": "smoketest",
        "base_config": str(base_path),
        "output_root": str(tmp_dir / "matrix"),
        "benchmark": "equal_weight_rebalanced",
        "variants": [
            {"name": "meacd", "overrides": {"agent": {"policy_type": "dirichlet", "critic_type": "tqc"}}},
            {"name": "vanilla", "overrides": {}},
        ],
        "seeds": [0, 1],
        "folds": [0],
    }
    matrix_path = tmp_dir / "matrix.yaml"
    matrix_path.write_text(yaml.safe_dump(matrix), encoding="utf-8")

    root = run_matrix(matrix_path, jobs=1)
    return {"root": root, "matrix_path": matrix_path}


@pytest.fixture
def sample_prices() -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=80, freq="D")
    data = {
        "SPY": np.linspace(100, 120, len(index)),
        "QQQ": np.linspace(80, 130, len(index)),
        "TLT": np.linspace(110, 105, len(index)),
    }
    return pd.DataFrame(data, index=index)


@pytest.fixture
def base_config(tmp_path) -> dict:
    raw = {
        "experiment": {"name": "test", "output_dir": str(tmp_path / "runs"), "seed": 7},
        "data": {
            "provider": "synthetic",
            "cache_dir": str(tmp_path / "cache"),
            "start_date": "2020-01-01",
            "end_date": "2020-12-31",
            "tickers": ["SPY", "QQQ", "TLT"],
            "train_ratio": 0.6,
            "val_ratio": 0.2,
            "normalize_features": True,
            "synthetic": {
                "periods": 220,
                "annual_drift": [0.08, 0.12, 0.04],
                "annual_volatility": [0.16, 0.22, 0.09],
                "start_price": 100.0,
            },
        },
        "environment": {
            "window_size": 5,
            "transaction_cost": 0.001,
            "reward_scale": 1.0,
            "reward_mode": "log_return",
            "initial_cash": 1.0,
        },
        "agent": {
            "hidden_dim": 32,
            "gamma": 0.99,
            "tau": 0.005,
            "actor_lr": 0.001,
            "critic_lr": 0.001,
            "alpha_lr": 0.001,
            "batch_size": 4,
            "replay_size": 100,
            "warmup_steps": 4,
            "updates_per_step": 1,
            "entropy_tuning": True,
            "alpha": 0.2,
            "target_entropy_scale": 1.0,
        },
        "training": {
            "episodes": 2,
            "max_steps_per_episode": 16,
            "eval_every": 1,
            "checkpoint_every": 1,
            "device": "cpu",
            "tensorboard": False,
        },
        "benchmarks": {"periodic_rebalance_frequency": 5},
    }
    return validate_config(raw)
