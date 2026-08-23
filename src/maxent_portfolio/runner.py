"""Matrix runner: variants x folds x seeds with resume, plus stitched-OOS aggregation.

A matrix YAML looks like:

    name: headline
    base_config: configs/base.yaml
    benchmark: equal_weight_rebalanced
    variants:
      - name: meacd
        overrides: {}
      - name: vanilla
        overrides: {agent: {policy_type: gaussian_softmax, critic_type: twin_q}}
    seeds: [0, 1, 2]
    folds: [0, 1, 2, 3, 4]

Run layout: ``<output_root>/<variant>/fold<j>/seed<k>/``. A run whose
``results.json`` already exists is skipped, so an interrupted matrix resumes
where it stopped. ``aggregate.json`` collects per-run test metrics, per-
variant/fold statistics across seeds, stitched out-of-sample equity per
variant x seed (test windows concatenated chronologically), bootstrap CIs,
PSR vs the configured benchmark, and the paired fold x seed delta between the
first two variants.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .config import deep_merge, load_raw_config
from .log import get_logger
from .metrics import compute_metrics
from .schema import validate_config
from .stats import (
    annualized_sharpe,
    block_bootstrap_ci,
    paired_bootstrap_delta_ci,
    probabilistic_sharpe_ratio,
)
from .utils import save_json

logger = get_logger(__name__)

HEADLINE_METRICS = ("sharpe", "annualized_return", "volatility", "max_drawdown", "calmar", "sortino")


def load_matrix(matrix_path: str | Path) -> dict:
    matrix = load_raw_config(matrix_path)
    for key in ("name", "base_config", "variants", "seeds", "folds"):
        if key not in matrix:
            raise ValueError(f"Matrix config must define '{key}'")
    if not isinstance(matrix["variants"], list) or not matrix["variants"]:
        raise ValueError("Matrix 'variants' must be a non-empty list")
    for variant in matrix["variants"]:
        if "name" not in variant:
            raise ValueError("Every matrix variant needs a 'name'")
    return matrix


def build_job_configs(matrix: dict, output_root: Path) -> list[dict]:
    base = load_raw_config(matrix["base_config"])
    jobs: list[dict] = []
    for variant in matrix["variants"]:
        for fold in matrix["folds"]:
            for seed in matrix["seeds"]:
                config = deep_merge(base, variant.get("overrides", {}))
                run_dir = output_root / variant["name"] / f"fold{fold}" / f"seed{seed}"
                config["experiment"] = {
                    **config.get("experiment", {}),
                    "name": variant["name"],
                    "seed": int(seed),
                    "output_dir": str(run_dir),
                    "exact_output_dir": True,
                }
                config.setdefault("data", {})["fold_index"] = int(fold)
                jobs.append(validate_config(config))
    return jobs


def _execute_job(payload: dict) -> dict:
    """Run one (variant, fold, seed) training job in a worker process."""
    config = payload["config"]
    torch_threads = payload.get("torch_threads")
    if torch_threads:
        import torch

        torch.set_num_threads(int(torch_threads))
    from .training import train_experiment

    run_dir = Path(config["experiment"]["output_dir"])
    try:
        results = train_experiment(config)
        return {"run_dir": str(run_dir), "status": "ok", "test_sharpe": results["test"]["sharpe"]}
    except Exception as exc:  # noqa: BLE001 - matrix must survive individual failures
        return {"run_dir": str(run_dir), "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def run_matrix(matrix_path: str | Path, jobs: int = 1, summarize_only: bool = False) -> Path:
    matrix = load_matrix(matrix_path)
    output_root = Path(matrix.get("output_root", f"runs/{matrix['name']}"))

    if not summarize_only:
        configs = build_job_configs(matrix, output_root)
        pending = [
            config for config in configs if not (Path(config["experiment"]["output_dir"]) / "results.json").exists()
        ]
        skipped = len(configs) - len(pending)
        if skipped:
            logger.info("Resume: skipping %d completed runs", skipped)
        logger.info("Matrix %s: %d runs to execute (jobs=%d)", matrix["name"], len(pending), jobs)

        torch_threads = max(1, (os.cpu_count() or 4) // max(1, jobs)) if jobs > 1 else None
        payloads = [{"config": config, "torch_threads": torch_threads} for config in pending]
        if payloads:
            if jobs > 1:
                with ProcessPoolExecutor(max_workers=jobs) as pool:
                    futures = {pool.submit(_execute_job, payload): payload for payload in payloads}
                    for future in as_completed(futures):
                        outcome = future.result()
                        logger.info("run %s -> %s", outcome["run_dir"], outcome.get("test_sharpe", outcome))
            else:
                for payload in payloads:
                    outcome = _execute_job(payload)
                    logger.info("run %s -> %s", outcome["run_dir"], outcome.get("test_sharpe", outcome))

    summarize_matrix(output_root, matrix)
    return output_root


def _load_run(run_dir: Path) -> tuple[dict, pd.DataFrame] | None:
    results_path = run_dir / "results.json"
    timeseries_path = run_dir / "eval" / "test_timeseries.csv"
    if not results_path.exists() or not timeseries_path.exists():
        return None
    import json

    results = json.loads(results_path.read_text(encoding="utf-8"))
    timeseries = pd.read_csv(timeseries_path, index_col=0, parse_dates=True)
    return results, timeseries


def summarize_matrix(output_root: Path, matrix: dict) -> dict:
    benchmark_name = matrix.get("benchmark", "equal_weight_rebalanced")
    variants = [variant["name"] for variant in matrix["variants"]]
    seeds = [int(seed) for seed in matrix["seeds"]]
    folds = [int(fold) for fold in matrix["folds"]]

    run_rows: list[dict] = []
    stitched_frames: dict[str, dict[int, list[pd.DataFrame]]] = {v: {s: [] for s in seeds} for v in variants}
    benchmark_frames: list[pd.DataFrame] = []

    for variant in variants:
        for fold in folds:
            for seed in seeds:
                run_dir = output_root / variant / f"fold{fold}" / f"seed{seed}"
                loaded = _load_run(run_dir)
                if loaded is None:
                    logger.warning("Missing run: %s", run_dir)
                    continue
                results, timeseries = loaded
                run_rows.append({"variant": variant, "fold": fold, "seed": seed, **results["test"]})
                stitched_frames[variant][seed].append(timeseries)
                if variant == variants[0] and seed == seeds[0]:
                    benchmark_path = run_dir / "eval" / "benchmarks" / f"{benchmark_name}.csv"
                    if benchmark_path.exists():
                        benchmark_frames.append(pd.read_csv(benchmark_path, index_col=0, parse_dates=True))

    runs_frame = pd.DataFrame(run_rows)
    if not runs_frame.empty:
        runs_frame.to_csv(output_root / "summary.csv", index=False)

    per_variant_fold: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for variant in variants:
        per_variant_fold[variant] = {}
        for fold in folds:
            subset = (
                runs_frame[(runs_frame.get("variant") == variant) & (runs_frame.get("fold") == fold)]
                if not runs_frame.empty
                else pd.DataFrame()
            )
            if subset.empty:
                continue
            per_variant_fold[variant][str(fold)] = {
                metric: {"mean": float(subset[metric].mean()), "std": float(subset[metric].std(ddof=0))}
                for metric in HEADLINE_METRICS
                if metric in subset
            }

    benchmark_series = None
    benchmark_sharpe = 0.0
    if benchmark_frames:
        benchmark_stitched = pd.concat(benchmark_frames).sort_index()
        benchmark_series = benchmark_stitched["net_return"]
        benchmark_sharpe = annualized_sharpe(benchmark_series.to_numpy())

    stitched_summary: dict[str, dict] = {}
    for variant in variants:
        per_seed_metrics: dict[str, dict] = {}
        per_seed_series: list[pd.Series] = []
        for seed in seeds:
            frames = stitched_frames[variant][seed]
            if not frames:
                continue
            stitched = pd.concat(frames).sort_index()
            net = stitched["net_return"]
            per_seed_series.append(net)
            metrics = compute_metrics(
                net.to_numpy(),
                stitched["turnover"].to_numpy(),
                gross_returns=stitched["gross_return"].to_numpy(),
            )
            metrics["psr_vs_benchmark"] = probabilistic_sharpe_ratio(net.to_numpy(), benchmark_sharpe)
            per_seed_metrics[str(seed)] = metrics
        if not per_seed_metrics:
            continue

        sharpe_values = np.array([m["sharpe"] for m in per_seed_metrics.values()])
        ensemble = pd.concat(per_seed_series, axis=1).mean(axis=1).sort_index()
        ci_low, ci_high = block_bootstrap_ci(ensemble.to_numpy(), annualized_sharpe, n_boot=2000, seed=0)
        stitched_summary[variant] = {
            "per_seed": per_seed_metrics,
            "sharpe_mean": float(sharpe_values.mean()),
            "sharpe_std": float(sharpe_values.std(ddof=0)),
            "ensemble_sharpe": annualized_sharpe(ensemble.to_numpy()),
            "ensemble_sharpe_ci95": [ci_low, ci_high],
            "ensemble_psr_vs_benchmark": probabilistic_sharpe_ratio(ensemble.to_numpy(), benchmark_sharpe),
        }

    comparison = None
    if len(variants) >= 2 and not runs_frame.empty:
        first, second = variants[0], variants[1]
        merged = runs_frame[runs_frame["variant"] == first].merge(
            runs_frame[runs_frame["variant"] == second],
            on=["fold", "seed"],
            suffixes=("_a", "_b"),
        )
        if len(merged) >= 2:
            deltas = (merged["sharpe_a"] - merged["sharpe_b"]).to_numpy()
            comparison = {
                "variant_a": first,
                "variant_b": second,
                "metric": "sharpe",
                **paired_bootstrap_delta_ci(deltas, seed=0),
            }

    benchmark_metrics = None
    if benchmark_series is not None:
        benchmark_metrics = compute_metrics(benchmark_series.to_numpy())
        benchmark_metrics["name"] = benchmark_name

    aggregate = {
        "matrix": matrix["name"],
        "variants": variants,
        "seeds": seeds,
        "folds": folds,
        "benchmark": benchmark_metrics,
        "per_variant_fold": per_variant_fold,
        "stitched": stitched_summary,
        "paired_comparison": comparison,
        "n_runs": len(run_rows),
    }
    save_json(aggregate, output_root / "aggregate.json")
    logger.info("Aggregate written to %s", output_root / "aggregate.json")
    return aggregate
