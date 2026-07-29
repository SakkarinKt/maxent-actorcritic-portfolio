"""Matrix-runner integration test (slow): 2 variants x 2 seeds x 1 fold, tiny budget."""

from __future__ import annotations

import json

import pytest
import yaml

from maxent_portfolio.runner import run_matrix


def _base_config(tmp_path) -> dict:
    return {
        "experiment": {"name": "matrixbase", "output_dir": str(tmp_path / "unused"), "seed": 7},
        "data": {
            "provider": "synthetic",
            "cache_dir": str(tmp_path / "cache"),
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


@pytest.mark.slow
def test_matrix_runner_end_to_end_with_resume(tmp_path):
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(_base_config(tmp_path)), encoding="utf-8")

    matrix = {
        "name": "smoketest",
        "base_config": str(base_path),
        "output_root": str(tmp_path / "matrix"),
        "benchmark": "equal_weight_rebalanced",
        "variants": [
            {"name": "meacd", "overrides": {"agent": {"policy_type": "dirichlet", "critic_type": "tqc"}}},
            {"name": "vanilla", "overrides": {}},
        ],
        "seeds": [0, 1],
        "folds": [0],
    }
    matrix_path = tmp_path / "matrix.yaml"
    matrix_path.write_text(yaml.safe_dump(matrix), encoding="utf-8")

    root = run_matrix(matrix_path, jobs=1)

    for variant in ("meacd", "vanilla"):
        for seed in (0, 1):
            run_dir = root / variant / "fold0" / f"seed{seed}"
            assert (run_dir / "results.json").exists()
            assert (run_dir / "eval" / "test_timeseries.csv").exists()

    aggregate = json.loads((root / "aggregate.json").read_text(encoding="utf-8"))
    assert aggregate["n_runs"] == 4
    assert set(aggregate["stitched"]) == {"meacd", "vanilla"}
    for variant_summary in aggregate["stitched"].values():
        assert "ensemble_sharpe_ci95" in variant_summary
        assert set(variant_summary["per_seed"]) == {"0", "1"}
        for seed_metrics in variant_summary["per_seed"].values():
            assert "psr_vs_benchmark" in seed_metrics
    assert aggregate["paired_comparison"] is not None
    assert aggregate["paired_comparison"]["n_pairs"] == 2
    assert (root / "summary.csv").exists()

    # resume: nothing retrains, results files untouched
    marker = root / "meacd" / "fold0" / "seed0" / "results.json"
    mtime = marker.stat().st_mtime_ns
    run_matrix(matrix_path, jobs=1)
    assert marker.stat().st_mtime_ns == mtime
