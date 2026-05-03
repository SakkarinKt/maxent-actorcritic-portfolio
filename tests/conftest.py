from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import pytest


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
def base_config(tmp_path) -> Dict:
    return {
        "experiment": {"name": "test", "output_dir": str(tmp_path / "runs"), "seed": 7},
        "data": {
            "provider": "synthetic",
            "cache_dir": str(tmp_path / "cache"),
            "start_date": "2020-01-01",
            "end_date": "2020-03-31",
            "tickers": ["SPY", "QQQ", "TLT"],
            "train_ratio": 0.6,
            "val_ratio": 0.2,
            "feature_columns": ["return_1d", "return_5d", "volatility_20d", "momentum_20d"],
            "normalize_features": True,
        },
        "environment": {
            "window_size": 5,
            "transaction_cost": 0.001,
            "risk_penalty": 0.0,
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
