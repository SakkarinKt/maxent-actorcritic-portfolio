"""Matrix-runner integration tests (slow): layout, aggregation, resume."""

from __future__ import annotations

import json

import pytest

from maxent_portfolio.runner import run_matrix


@pytest.mark.slow
def test_matrix_layout_and_aggregate(mini_matrix):
    root = mini_matrix["root"]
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


@pytest.mark.slow
def test_matrix_resume_skips_completed_runs(mini_matrix):
    root = mini_matrix["root"]
    marker = root / "meacd" / "fold0" / "seed0" / "results.json"
    mtime = marker.stat().st_mtime_ns
    run_matrix(mini_matrix["matrix_path"], jobs=1)
    assert marker.stat().st_mtime_ns == mtime
