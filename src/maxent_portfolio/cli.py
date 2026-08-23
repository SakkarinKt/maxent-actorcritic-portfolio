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
    parser.add_argument("--fold", type=int, default=None, help="Walk-forward fold index override.")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    if args.fold is not None:
        config["data"]["fold_index"] = args.fold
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


def fetch_data_main() -> None:
    from .data_vendor import UNIVERSE_10, vendor_data

    parser = argparse.ArgumentParser(description="Fetch (or synthesize) the vendored market-data snapshot.")
    parser.add_argument("--output", default="data/vendored", help="Directory for the snapshot files.")
    parser.add_argument("--start", default="2010-01-01", help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", default="2024-12-31", help="End date (YYYY-MM-DD).")
    parser.add_argument("--tickers", default=",".join(UNIVERSE_10), help="Comma-separated ticker list.")
    parser.add_argument(
        "--source",
        default="auto",
        choices=["auto", "yahoo", "stooq", "synthetic"],
        help="Data source; auto tries yahoo, then stooq, then a labeled synthetic snapshot.",
    )
    parser.add_argument("--seed", type=int, default=2024, help="Seed for the synthetic fallback.")
    args = parser.parse_args()

    setup_logging()
    metadata = vendor_data(
        output_dir=args.output,
        tickers=[ticker.strip() for ticker in args.tickers.split(",") if ticker.strip()],
        start=args.start,
        end=args.end,
        source=args.source,
        seed=args.seed,
    )
    print(f"{args.output} (source={metadata['source']})")


def matrix_main() -> None:
    from .runner import run_matrix

    parser = argparse.ArgumentParser(description="Run a variants x folds x seeds experiment matrix (resumable).")
    parser.add_argument("--config", default="configs/matrix.yaml", help="Path to the matrix YAML config.")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument(
        "--summarize-only", action="store_true", help="Skip training; only rebuild summary.csv/aggregate.json."
    )
    args = parser.parse_args()

    setup_logging()
    output_root = run_matrix(args.config, jobs=args.jobs, summarize_only=args.summarize_only)
    print(output_root / "aggregate.json")


def report_main() -> None:
    from .report import generate_matrix_report, generate_run_report

    parser = argparse.ArgumentParser(description="Generate the paper-style report (Markdown + HTML + LaTeX tables).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--matrix-dir", default=None, help="Matrix output root (contains aggregate.json).")
    source.add_argument("--run-dir", default=None, help="Single run directory (contains results.json).")
    parser.add_argument("--output", default=None, help="Report output directory (default: reports/<name>).")
    parser.add_argument("--title", default=None, help="Report title override (matrix mode).")
    args = parser.parse_args()

    setup_logging()
    if args.matrix_dir:
        output = args.output or Path("reports") / Path(args.matrix_dir).name
        result = generate_matrix_report(args.matrix_dir, output, title=args.title)
    else:
        output = args.output or Path("reports") / Path(args.run_dir).name
        result = generate_run_report(args.run_dir, output)
    print(result / "report.html")


def allocate_main() -> None:
    import json

    from .allocate import format_allocation, generate_allocation

    parser = argparse.ArgumentParser(description="Emit today's target portfolio weights from a trained checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a v2 checkpoint (e.g. best_validation.pt).")
    parser.add_argument("--as-of", default=None, help="Use data up to this date (YYYY-MM-DD); default latest.")
    parser.add_argument("--holdings", default=None, help="Optional JSON file with current weights {ticker: w}.")
    parser.add_argument("--output", default=None, help="Optional path to write the allocation JSON.")
    args = parser.parse_args()

    setup_logging()
    holdings = None
    if args.holdings:
        holdings = json.loads(Path(args.holdings).read_text(encoding="utf-8"))
    allocation = generate_allocation(args.checkpoint, as_of=args.as_of, holdings=holdings)
    if args.output:
        save_json(allocation, args.output)
    print(format_allocation(allocation))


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
