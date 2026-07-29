# Architecture & Method

This document explains how the pieces fit together and why the algorithmic
choices are what they are. Code references are repo-relative.

## Data flow

```
fetch-data ──> data/vendored/{prices.csv, aux.csv, METADATA.json}
                     │
prepare_dataset (src/maxent_portfolio/data.py)
  ├─ provider: vendored | yahoo | csv | synthetic (correlated + regimes)
  ├─ features.engineer_features: basic (4/ticker) or rich (7/ticker + 3 cross-asset + rf/VIX)
  ├─ walk_forward_splits: expanding train / 12m val / calendar-year test folds
  └─ normalize_features: z-score fit on THAT FOLD's train only
                     │
PortfolioEnv (env.py)  ←──────────── accounting.rebalance_and_accrue ────────────→  benchmarks.py
  obs = window of features + current holdings          (single shared cost/drift/rf engine)
  reward = scale · (log1p(net) − penalties)
                     │
SACAgent (sac.py): DirichletPolicy | GaussianPolicy  ×  TQC | twin-Q
                     │
train_experiment (training.py): random-start episodes, uniform-simplex warmup,
  per-episode validation, best-checkpoint selection, final test evaluation,
  benchmark suite on identical dates → results.json + eval/*.csv
                     │
runner.py (matrix CLI): variants × folds × seeds, resume, aggregate.json
                     │
report.py (report CLI): Markdown + self-contained HTML + LaTeX tables
allocate.py (allocate CLI): checkpoint → next-session target weights JSON
```

## Why a Dirichlet policy

A long-only, fully-invested portfolio action lives on the probability simplex
Δ^(K−1). The common SAC adaptation — squash a Gaussian with tanh, then softmax —
has a subtle but consequential defect: softmax is rank-deficient (it collapses a
K-dimensional latent onto a (K−1)-dimensional manifold), so **no density exists
for the emitted action**, and the log-probability used in the entropy bonus is
that of the pre-projection latent. Maximum-entropy RL then regularizes the wrong
distribution.

`DirichletPolicy` (networks.py) makes the policy distribution *native* to the
simplex:

- The actor outputs concentrations `α(s) = min_c + softplus(head(s))`, clamped
  at `max_c` (defaults 1.0 / 1e4). With `min_c ≥ 1` the density is bounded and
  the mode interior; large *relative* concentrations still push the mean
  arbitrarily close to a corner, so concentrated allocations remain expressible.
- `torch.distributions.Dirichlet.rsample()` provides pathwise gradients via
  implicit reparameterization, so the standard SAC actor loss applies unchanged.
- The log-probability and entropy are exact on the simplex.

**Target entropy.** The SAC temperature α is auto-tuned toward a target entropy.
The box-space heuristic `−scale·K` is meaningless for a simplex density (whose
differential entropy is ≤ `−lgamma(K)`, attained by the uniform Dirichlet, and
unbounded below). We therefore anchor at the maximum:

```
H_target = −lgamma(K) − offset        (offset in nats, config agent.target_entropy_offset)
```

For the 10-ETF universe (K = 11): H_max ≈ −15.10, default target ≈ −16.10.

## Why truncated-quantile critics

Daily financial returns are heavy-tailed and noisy; Q-overestimation is the
classic SAC failure mode and clip-by-min over two critics is a blunt tool. TQC
(Kuznetsov et al., 2020) models the full return distribution with M quantile
atoms per critic and controls overestimation *smoothly*: pool all N·M target
atoms, sort, drop the top `d·N`, and regress every kept atom with the quantile
Huber loss. The actor maximizes the mean over all atoms. LayerNorm in critic
MLPs stabilizes small-batch CPU training. Defaults: N=3, M=25, d=2
(`sac.py:_update_tqc`, `truncated_target_atoms`, `quantile_huber_loss`).

The vanilla twin-Q path is kept bit-for-bit (`_update_twin_q`) so the baseline
in every comparison is the *repaired* original algorithm, not a strawman.

## Evaluation protocol (the measurement rails)

1. **One accountant.** `accounting.rebalance_and_accrue` is the only place
   portfolio arithmetic happens: L1 turnover against post-drift holdings,
   multiplicative cost `net = (1−cost)·(1+gross) − 1`, weight drift by realized
   growth, cash accruing the ^IRX daily rate. Env and all benchmarks share it.
2. **Identical dates.** Evaluation envs trade every date of their split
   (observation windows may look back across the split boundary — strictly past
   data); benchmarks run on exactly `env.trading_dates`.
3. **Walk-forward.** For each test year Y ∈ {2020…2024}: train on 2011→(Y−1 −12m),
   validate on the 12 months before Y (checkpoint selection only), test on Y
   exactly once with the best-validation checkpoint. Per-fold normalization
   statistics are fit on that fold's train split only.
4. **Multi-seed + stitching.** The matrix runs every (variant, fold, seed);
   per-seed test windows are concatenated into one 2020–2024 out-of-sample
   series. Reported: per-seed mean ± std, ensemble (across-seed mean series)
   Sharpe with stationary-block-bootstrap 95% CI, Probabilistic Sharpe Ratio vs
   the equal-weight benchmark, and the paired fold×seed ΔSharpe bootstrap CI
   between variants.
5. **Never reported:** validation numbers as results, gross returns, single
   seeds, or agent-vs-benchmark comparisons on different windows.

## Checkpoint format (v2)

`SACAgent.save` writes: version, the full `SACConfig`, actor + critic + target
state dicts (N-critic lists), temperature state, and a metadata block holding
the resolved training config, feature-normalization statistics, and the ticker
universe. `allocate` rebuilds inference end-to-end from the checkpoint alone;
v1 (pre-rework) checkpoints are rejected with a clear error.

## Extension points

- **New policy/critic**: add a class in `networks.py`, a branch in
  `build_policy`/`build_critic`, and a `Literal` value in `schema.py`.
- **New benchmark**: a factory returning a `StrategyFn` in `benchmarks.py`,
  registered in `default_strategies`.
- **New features**: extend `features.py`; the schema's `feature_set` selects.
- **New experiment axis**: a variant override block in a matrix YAML — no code.
