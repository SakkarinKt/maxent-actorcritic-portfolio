from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.slow
def test_training_smoke_subprocess(tmp_path):
    config = {
        "experiment": {"name": "smoke", "output_dir": str(tmp_path / "runs"), "seed": 7},
        "data": {
            "provider": "synthetic",
            "cache_dir": str(tmp_path / "cache"),
            "start_date": "2020-01-01",
            "end_date": "2020-12-31",
            "tickers": ["SPY", "QQQ", "TLT"],
            "train_ratio": 0.6,
            "val_ratio": 0.2,
            "synthetic": {
                "periods": 200,
                "annual_drift": [0.08, 0.12, 0.04],
                "annual_volatility": [0.16, 0.22, 0.09],
                "start_price": 100.0,
            },
        },
        "environment": {"window_size": 10, "transaction_cost": 0.001, "initial_cash": 1.0},
        "agent": {
            "hidden_dim": 32,
            "batch_size": 8,
            "replay_size": 1000,
            "warmup_steps": 16,
        },
        "training": {
            "episodes": 1,
            "max_steps_per_episode": 64,
            "device": "cpu",
            "tensorboard": False,
        },
    }

    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    train_script = Path(sys.executable).with_name("train")
    command = (
        [str(train_script), "--config", str(config_path)]
        if train_script.exists()
        else [
            sys.executable,
            "-c",
            f"import sys; sys.argv=['train','--config',{str(config_path)!r}]; "
            "from maxent_portfolio.cli import train_main; train_main()",
        ]
    )
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    run_dir = Path(result.stdout.strip().splitlines()[-1])
    assert (run_dir / "config.json").exists()
    assert (run_dir / "training_metrics.csv").exists()
    assert (run_dir / "results.json").exists()
    assert (run_dir / "eval" / "test_timeseries.csv").exists()
