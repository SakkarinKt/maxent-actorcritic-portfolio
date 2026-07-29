# MaxEnt Actor-Critic Portfolio

Maximum-entropy reinforcement learning for **daily long-only portfolio allocation** with a cash bucket —
built as a research-grade proof of concept with production-style rails: reproducible data snapshots,
walk-forward evaluation, net-of-cost accounting, multi-seed statistics, generated paper-style reports,
and a one-command allocation CLI.

**The headline algorithm (`meacd`)** replaces the usual tanh→softmax simplex projection with a
**Dirichlet policy** (an exact, reparameterized maximum-entropy distribution *on* the simplex — the
entropy bonus finally regularizes the actual emitted action) and upgrades the value side to
**truncated-quantile critics (TQC)** with LayerNorm for overestimation control on noisy financial
returns. The original Gaussian-softmax SAC is retained as a config-selectable ablation baseline.

> This is research software, not investment advice. See [Limitations](#limitations).

## Quickstart

```bash
# environment (conda keeps python/binary deps aligned; plain pip works too)
conda env create -f environment.yml && conda activate maxent-portfolio
pip install -e '.[dev]'
pytest -q -m "not slow"          # fast test suite, no network needed

# 1. data snapshot (10 ETFs + ^IRX/^VIX, 2010-2024; committed for reproducibility)
fetch-data                        # yfinance -> Stooq -> labeled synthetic fallback

# 2. single training run (Dirichlet+TQC, walk-forward fold 0)
train --config configs/base.yaml --fold 0

# 3. full experiment matrix (variants x folds x seeds, resumable)
matrix --config configs/matrix.yaml --jobs 4

# 4. paper-style report (Markdown + self-contained HTML + LaTeX tables)
report --matrix-dir runs/headline --output reports/headline

# 5. today's target weights from the best checkpoint
allocate --checkpoint runs/headline/meacd/fold4/seed0/checkpoints/best_validation.pt
```

## What's inside

| Area | What it does |
|---|---|
| **Policy** | `DirichletPolicy`: concentration `α(s) = min_c + softplus(head(s))`; exact log-prob/entropy on the simplex; deterministic action = Dirichlet mean. Target entropy anchored at the simplex maximum: `−lgamma(K) − offset` nats. |
| **Critics** | TQC: N quantile critics × M atoms; pooled target atoms sorted with the top `d·N` dropped; quantile-Huber loss; LayerNorm. Twin-Q retained for the vanilla baseline. |
| **Environment** | Long-only weights + cash; observation = lookback window of engineered features + current holdings; weights **drift** with realized returns; linear transaction costs; optional turnover cap, drawdown penalty, and portfolio-level `λ·wᵀΣ̂w` risk penalty; cash accrues the ^IRX risk-free rate. |
| **Accounting** | One engine (`accounting.py`) shared by the agent env and every benchmark — identical cost/drift/rf model, identical trading dates. All reported metrics are **net of costs**. |
| **Data** | Vendored snapshot (`data/vendored/`): 10 ETFs (SPY QQQ IWM EFA EEM TLT IEF LQD GLD DBC) + ^IRX/^VIX, 2010–2024, with checksums and provenance metadata. Rich feature set: 7 per-ticker (multi-horizon returns/momentum/vol/downside-vol/drawdown-state) + 3 cross-asset aggregates + rf/VIX levels. |
| **Evaluation** | Expanding-train **walk-forward** (test years 2020–2024, 12-month validation before each), best-validation checkpoint applied once per fold; multi-seed matrix with stitched out-of-sample series, stationary-block-bootstrap CIs, **Probabilistic Sharpe Ratio**, and paired fold×seed bootstrap for variant comparison. |
| **Baselines** | Equal-weight (rebalanced & buy-hold), 60/40, inverse-volatility, time-series momentum, naive mean-variance, SPY buy-hold, random — all through the same accountant on the same dates. |
| **Reporting** | `report` generates Markdown + fully self-contained HTML (embedded figures) + LaTeX table exports: equity/drawdown/allocation charts, training diagnostics, seed distributions, per-fold bars, headline tables with CIs. |
| **Product surface** | `allocate` loads a checkpoint (config + normalization + universe embedded), rebuilds features from the latest data, and emits next-session target weights as JSON + a terminal table, with stale-data and synthetic-data warnings. |

## Data provenance

`data/vendored/METADATA.json` records the source, span, row count, and checksums of the committed
snapshot. **The currently committed snapshot is synthetic** (correlated, regime-switching GBM
calibrated to 2010–2024 ETF behavior) because this repository was last built in an environment
without market-data egress — see `data/vendored/SYNTHETIC_NOTICE.md`. The entire pipeline is
identical for real data: run `fetch-data` anywhere with network access and commit the refreshed
files. Results below must be read as a **methodology validation** until then.

## Results

<!-- RESULTS:BEGIN -->
Latest committed campaign: **headline** — meacd (Dirichlet+TQC) vs vanilla SAC, 3 seeds × 5
walk-forward folds (test years 2020–2024), everything net of costs on identical dates. Full report
with figures: [`docs/results/report.md`](docs/results/report.md).

| Variant | AnnRet | Vol | Sharpe (per-seed) | MaxDD | AnnTurn | PSR vs EW |
|---|---|---|---|---|---|---|
| meacd (Dirichlet+TQC) | −2.8% | 12.3% | −0.17 ± 0.05 | −27.5% | 15.4× | 0.44 |
| vanilla SAC | −2.5% | 11.9% | −0.15 ± 0.02 | −27.1% | 14.5× | 0.45 |
| equal-weight (benchmark) | −2.2% | 13.0% | −0.11 | −28.8% | 2.3× | — |
| tsmom (best baseline) | +2.4% | 13.0% | +0.24 | −16.4% | 6.8× | — |

**Honest read (pre-registered criteria):** on this *synthetic* snapshot the paired meacd-vs-vanilla
ΔSharpe is −0.02 with 95% CI [−0.14, +0.08] — statistically indistinguishable — and both agents track
the equal-weight portfolio minus their cost drag (~1.5%/yr). That is the *correct* outcome on data
whose cross-section is unpredictable by construction: the repaired evaluation rails report a null
instead of manufacturing an edge (the pre-fix pipeline, which compared validation vs test on different
dates, gross of costs, through a mismatched eval network, would not have). Notably, time-series
momentum *does* profit from the synthetic regime persistence — a temporal edge the agents did not
discover at this budget, and a concrete hypothesis to test on real data. The entropy machinery itself
behaved exactly as designed (policy entropy converged onto the −lgamma(K)−offset target with smooth
temperature adaptation). **The scientific comparison on real markets is one `fetch-data` + one
`matrix` command away.**

**Ablations** ([`docs/results/ablations/report.md`](docs/results/ablations/report.md), fold 2022, 2
seeds): the single decisive factor is the **maximum-entropy term itself** — with `entropy_off`
(exact α = 0) the agent collapses from Sharpe ≈ +0.41 to +0.10 with 25× the across-seed variance,
double the volatility, and −31% vs −13.5% max drawdown. Policy family (Dirichlet vs
Gaussian-softmax), critic family (TQC vs twin-Q), entropy-target offset, and window size are all
second-order on this data; doubling transaction costs to 20 bps shaves ~0.03 Sharpe. In short:
*max-ent regularization is what buys stability and risk control here.*
<!-- RESULTS:END -->

## Configuration

Everything is YAML + [pydantic-validated](src/maxent_portfolio/schema.py) (typos are errors, defaults
centralized). Key files:

- `configs/base.yaml` — meacd (Dirichlet+TQC) on the vendored 10-ETF universe, walk-forward.
- `configs/vanilla_sac.yaml` — the Gaussian-softmax twin-Q baseline on identical rails.
- `configs/matrix.yaml` — the headline 2-variant × 5-fold × 5-seed experiment matrix.
- `configs/matrix_smoke.yaml` — tiny end-to-end pipeline validation (~minutes).
- `configs/synthetic.yaml` — correlated regime-switching synthetic market for CI/sanity runs.
- `configs/ablations.yaml` — ablation axes for `sweep` (entropy off, cost levels, risk penalty, windows).

## Repository layout

```
src/maxent_portfolio/
├── accounting.py    # shared rebalance/cost/drift/rf engine
├── env.py           # gymnasium environment (net rewards, drift, random starts)
├── networks.py      # MLP, GaussianPolicy, DirichletPolicy, QNetwork, QuantileQNetwork
├── sac.py           # SACAgent: twin-Q and TQC update paths, checkpoint v2
├── features.py      # basic/rich feature engineering + risk-free series
├── data.py          # providers, correlated synthetic generator, walk-forward splits
├── data_vendor.py   # fetch-data implementation (yahoo -> stooq -> synthetic)
├── benchmarks.py    # rule-based strategy registry on the accountant
├── metrics.py       # net-of-cost performance metrics
├── stats.py         # block bootstrap, PSR, paired-delta CIs
├── training.py      # train/evaluate loop, checkpointing, results.json
├── runner.py        # resumable matrix runner + aggregation
├── plots.py / report.py  # figures + Markdown/HTML/LaTeX report generation
├── allocate.py      # checkpoint -> target-weights inference
└── cli.py           # train / evaluate / sweep / fetch-data / matrix / report / allocate
```

## Reproducibility

- Every run persists its resolved config, dataset splits, normalization statistics, per-episode
  metrics, evaluation timeseries, and benchmark series under `runs/…`.
- Checkpoints embed the config, feature-normalization stats, and universe (self-contained inference).
- Seeds control python/numpy/torch, the replay buffer, env episode starts, and the synthetic generator.
- The matrix runner is idempotent: interrupt and rerun; completed runs are skipped.
- CI (GitHub Actions) runs lint + the network-free test suite on every push.

## Limitations

- **The committed data snapshot is synthetic** (see above) until `fetch-data` is rerun with egress.
- No leverage or shorting; execution is one-day-ahead at close-to-close returns with linear costs —
  no intraday slippage/market-impact modeling.
- The ETF universe is hindsight-selected and survivorship-free by construction; single-name equity
  universes would need delisting handling.
- CPU-first: budgets are sized for laptop/CI hardware.
- A REST serving layer and Docker image are deliberately out of scope for this PoC (the `allocate`
  CLI is the product surface).

## Method notes

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module map, the Dirichlet-SAC and TQC math,
the target-entropy derivation, and the full evaluation protocol.
