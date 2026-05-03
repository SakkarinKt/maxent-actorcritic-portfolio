# MaxEnt Actor-Critic Portfolio Research MVP

This repository is a research-focused reinforcement learning project for long-only daily portfolio allocation with a cash bucket. The initial target is not production trading. It is a reproducible experimentation stack for training a maximum-entropy actor-critic baseline, comparing it against simple allocation rules, and documenting the results in a paper-style format.

## Objectives

- Reproducible SAC-style portfolio training with deterministic seeds and saved config snapshots.
- Config-driven ablations for entropy, transaction cost, risk penalty, and observation window.
- Risk-aware evaluation using common portfolio metrics.
- Paper-style reporting workflow via structured outputs and a README that captures setup, assumptions, and limitations.

## Project Layout

```text
configs/
  base.yaml
  ablations.yaml
  csv.yaml
  csv_v2.yaml
  v2.yaml
  yahoo.yaml
src/maxent_portfolio/
  cli.py
  config.py
  data.py
  env.py
  benchmarks.py
  metrics.py
  networks.py
  replay.py
  sac.py
  training.py
tests/
```

## Environment Definition

The environment is a daily-frequency Gymnasium-style portfolio task.

- Assets: a fixed starter universe of tickers plus an explicit cash bucket.
- Observation: flattened rolling feature window plus current portfolio weights.
- Action: target weights across all risky assets and cash. Actions are projected to the simplex with a softmax transform.
- Reward: scaled log portfolio growth after transaction costs, with optional equal-weight excess-return mode and volatility penalty.
- Constraints: long-only, no leverage, no shorting, no intraday execution.

## Model Summary

The baseline agent is a Soft Actor-Critic variant adapted to allocation weights.

- Actor: Gaussian policy with tanh squashing and softmax projection to valid portfolio weights.
- Critic: twin Q-networks with target networks.
- Entropy: configurable temperature with optional automatic tuning.
- Replay: off-policy replay buffer for sample-efficient updates.
- V2: validation-driven checkpoint selection, benchmark-relative rewards, drawdown-aware penalties, and turnover smoothing.

## Data Pipeline

The default setup uses a synthetic daily market generator so the project trains reliably even when external market-data endpoints are flaky on the local machine.

Default synthetic universe:

- `SPY`
- `QQQ`
- `TLT`
- `GLD`

Feature engineering currently includes:

- 1-day return
- 5-day return
- 20-day rolling volatility
- 20-day momentum

Features are standardized using training-split statistics only, then reused for validation and test splits. Data and processed splits are persisted under each run directory so repeated experiments can be traced and reproduced.

For real data without live Yahoo access, use the CSV provider. The simplest format is one wide CSV with a date column and one adjusted-close column per ticker:

```csv
Date,SPY,QQQ,TLT,GLD
2020-01-02,300.27,216.16,137.01,143.95
```

Place it at `data/local/prices.csv`, edit `configs/csv.yaml` if your file path or column names differ, then run:

```bash
train --config configs/csv.yaml
```

The CSV provider also supports one file per ticker through `data.csv.files` in the config; each file should have `Date` and `Close` columns unless overridden.

## Training

Recommended setup uses Conda with Python 3.11. The earlier `.venv` created from system Python 3.9 is not the safe path for this repo because current PyTorch wheels and NumPy 2.x can break there.

Create the safer environment:

```bash
conda env create -f environment.yml
conda activate maxent-portfolio
pip install -e '.[dev]'
```

If you prefer `venv`, use a Python 3.11 interpreter and keep the pinned dependency set from `pyproject.toml`.

Install dependencies first:

```bash
python3 -m pip install -e '.[dev]'
```

Train one experiment with the safe offline config:

```bash
train --config configs/base.yaml
```

Try real Yahoo Finance data only when your network path is healthy:

```bash
train --config configs/yahoo.yaml
```

Train from local downloaded prices:

```bash
train --config configs/csv.yaml
```

Run the v2 tuned research config:

```bash
train --config configs/v2.yaml
```

Run v2 on local CSV data:

```bash
train --config configs/csv_v2.yaml
```

This writes a run directory under `runs/` containing:

- `config.json`
- `dataset/features.csv`, `dataset/returns.csv`, `dataset/prices.csv`
- `training_metrics.csv`
- `results.json`
- `checkpoints/*.pt`
- `tensorboard/` logs only when `training.tensorboard=true`

If TensorBoard initialization is unstable on your machine, keep `training.tensorboard: false`. The main training loop, checkpoints, CSV metrics, and JSON summaries still work.

## Evaluation

Evaluate a trained checkpoint:

```bash
evaluate --config configs/base.yaml --checkpoint runs/<run>/checkpoints/episode_5.pt
```

V2 writes `checkpoints/best_validation.pt` whenever validation Sharpe improves. Prefer that checkpoint for test evaluation:

```bash
evaluate --config configs/v2.yaml --checkpoint runs/<run>/checkpoints/best_validation.pt
```

The benchmark suite includes:

- Buy-and-hold equal weight
- Periodic rebalance equal weight
- Random policy sanity check

Reported metrics:

- Cumulative return
- Annualized return
- Volatility
- Sharpe ratio
- Maximum drawdown
- Average turnover

## Ablations

Run the configured ablation sweep:

```bash
sweep --base-config configs/base.yaml --ablations configs/ablations.yaml
```

Included ablations:

- Entropy on vs off
- Low vs high transaction cost
- Risk penalty off vs on
- Short vs long observation window

## Testing

Run the test suite:

```bash
pytest
```

The suite covers:

- Config merging
- Feature engineering and split determinism
- Weight normalization and environment invariants
- Risk metric calculation
- Training smoke test when `torch` is available

## Experiment Table Template

Use this structure in future reports or README updates once runs are complete:

| Experiment | Sharpe | Max Drawdown | Volatility | Notes |
| --- | ---: | ---: | ---: | --- |
| SAC base | TBD | TBD | TBD | Default config |
| SAC no entropy | TBD | TBD | TBD | `entropy_tuning=false` |
| SAC high cost | TBD | TBD | TBD | `transaction_cost=0.005` |
| Equal weight | TBD | TBD | TBD | Benchmark |

## Reproducibility Notes

- Seed all random generators through `experiment.seed`.
- Persist every resolved config with the run output.
- Keep raw cached prices and processed splits under versioned run directories.
- Run comparisons on the same data span and ticker universe.
- Prefer the `maxent-portfolio` Conda environment from [`environment.yml`](/Users/whitesee/Documents/Side Project/maxent-actorcritic-portfolio/environment.yml) so Python and binary dependencies stay aligned.
- Use `configs/csv.yaml` for reproducible real-data runs once you have downloaded adjusted close prices.

## Known Limitations

- No leverage or shorting support in v1.
- Real-data quality, survivorship, corporate-action handling, and ticker-universe selection still matter; the CSV provider avoids live Yahoo failures but does not solve data quality.
- The actor uses a simplex projection rather than a more specialized portfolio distribution.
- Slippage, market impact, and realistic execution constraints are simplified.
- The repo assumes CPU by default; TensorBoard remains opt-in because it has been unstable on this local macOS runtime.
- Yahoo Finance access still depends on working outbound network and Yahoo endpoint availability; prefer cached or CSV data for repeatable experiments.
