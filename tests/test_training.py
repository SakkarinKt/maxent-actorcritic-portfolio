from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from maxent_portfolio.training import evaluate_saved_model, train_experiment


def test_train_experiment_end_to_end(base_config):
    results = train_experiment(base_config)
    run_dir = Path(results["run_dir"])

    assert (run_dir / "config.json").exists()
    assert (run_dir / "training_metrics.csv").exists()
    assert (run_dir / "results.json").exists()
    assert (run_dir / "dataset" / "normalization.json").exists()
    assert (run_dir / "eval" / "val_timeseries.csv").exists()
    assert (run_dir / "eval" / "test_timeseries.csv").exists()

    assert "validation" in results
    assert "test" in results
    assert "benchmarks_test" in results
    assert results["test"]["sharpe"] == results["test"]["sharpe"]  # not NaN

    training_frame = pd.read_csv(run_dir / "training_metrics.csv")
    assert not training_frame.isna().any().any()


def test_agent_and_benchmarks_evaluate_on_identical_dates(base_config):
    results = train_experiment(base_config)
    run_dir = Path(results["run_dir"])
    agent_ts = pd.read_csv(run_dir / "eval" / "test_timeseries.csv", index_col=0)
    benchmark_files = sorted((run_dir / "eval" / "benchmarks").glob("*.csv"))
    assert benchmark_files
    for path in benchmark_files:
        benchmark_ts = pd.read_csv(path, index_col=0)
        assert list(benchmark_ts.index) == list(agent_ts.index)


def test_checkpoint_roundtrip_reproduces_test_metrics(base_config):
    results = train_experiment(base_config)
    run_dir = Path(results["run_dir"])
    checkpoint = run_dir / "checkpoints" / "best_validation.pt"
    assert checkpoint.exists()

    metrics, timeseries = evaluate_saved_model(base_config, checkpoint)
    assert metrics == pytest.approx(results["test"], rel=1e-9, abs=1e-12)
    assert len(timeseries) > 0


def test_zero_updates_per_step_does_not_crash(base_config):
    base_config["agent"]["updates_per_step"] = 0
    base_config["training"]["episodes"] = 1
    results = train_experiment(base_config)
    assert "test" in results
