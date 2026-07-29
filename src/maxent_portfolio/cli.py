from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config, load_sweep_configs
from .log import setup_logging
from .training import evaluate_saved_model, train_experiment
from .utils import save_json


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train the max-entropy actor-critic portfolio agent.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to the base YAML config.")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    result = train_experiment(config)
    print(result["run_dir"])


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to the base YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path to evaluate.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    metrics, timeseries = evaluate_saved_model(config, args.checkpoint)
    if args.output:
        output_path = Path(args.output)
        save_json(metrics, output_path)
        timeseries.to_csv(output_path.with_suffix(".timeseries.csv"))
    print(metrics)


def sweep_main() -> None:
    parser = argparse.ArgumentParser(description="Run ablations from the ablation config.")
    parser.add_argument("--base-config", default="configs/base.yaml", help="Path to the base YAML config.")
    parser.add_argument("--ablations", default="configs/ablations.yaml", help="Path to the ablation YAML config.")
    parser.add_argument("--summary", default="runs/sweep_summary.json", help="Where to write the sweep summary.")
    args = parser.parse_args()

    setup_logging()
    results = {}
    for config in load_sweep_configs(args.base_config, args.ablations):
        results[config["experiment"]["name"]] = train_experiment(config)

    save_json(results, Path(args.summary))
    print(args.summary)
