# MaxEnt Actor-Critic Portfolio — ablations (fold 2022)

Generated 2026-07-29 08:49 UTC from <code>runs/ablations</code>. Variants: dirichlet_twin, gaussian_tqc, entropy_off, offset_2, cost_20bps, window_20; seeds: [0, 1]; walk-forward folds: [2]. All performance is net of transaction costs, on held-out test windows only, with the best-validation checkpoint per (fold, seed) applied exactly once. Primary benchmark: equal_weight_rebalanced.

Data: vendored snapshot, source <code>synthetic</code>, 2010-01-01 to 2024-12-31, 3913 rows, fetched 2026-07-29T05:58:26.175746+00:00. <strong>NOTE: this snapshot is SYNTHETIC</strong> (correlated regime-switching GBM; see data/vendored/SYNTHETIC_NOTICE.md). Numbers demonstrate the pipeline, not real-market performance; rerun fetch-data with network access for real data.

## Headline results

**Stitched out-of-sample performance (test windows concatenated per seed; mean across seeds unless noted)**

| Variant | AnnRet | Vol | Sharpe (per-seed) | Ensemble Sharpe [95% CI] | Sortino | Calmar | MaxDD | CVaR5 | AnnTurn | CostDrag | PSR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dirichlet_twin | 4.8% | 14.1% | 0.40 ± 0.01 | 0.40 [-1.18, 1.88] | 0.58 | 0.36 | -13.5% | -2.0% | 4.2 | 0.4% | 0.52 |
| gaussian_tqc | 4.8% | 14.0% | 0.40 ± 0.00 | 0.40 [-1.19, 1.88] | 0.58 | 0.36 | -13.4% | -2.0% | 4.4 | 0.5% | 0.52 |
| entropy_off | 0.0% | 27.2% | 0.10 ± 0.18 | 0.15 [-1.44, 1.62] | 0.16 | -0.02 | -30.8% | -3.7% | 3.4 | 0.3% | 0.42 |
| offset_2 | 5.0% | 14.1% | 0.42 ± 0.01 | 0.42 [-1.16, 1.89] | 0.60 | 0.37 | -13.5% | -2.0% | 4.5 | 0.5% | 0.53 |
| cost_20bps | 4.4% | 14.1% | 0.38 ± 0.01 | 0.38 [-1.20, 1.86] | 0.55 | 0.33 | -13.6% | -2.0% | 4.5 | 0.9% | 0.51 |
| window_20 | 4.8% | 14.5% | 0.40 ± 0.05 | 0.40 [-1.18, 1.87] | 0.58 | 0.35 | -13.9% | -2.1% | 5.8 | 0.6% | 0.52 |

Paired comparison (dirichlet_twin − gaussian_tqc, per-(fold, seed) test sharpe): mean Δ = 0.001, 95% bootstrap CI [-0.008, 0.009] (2 pairs; P(Δ>0) = 0.76). The interval includes zero.

## Equity, drawdown, and allocations

![Net equity, stitched across walk-forward test windows.](figures/equity.png)
*Net equity, stitched across walk-forward test windows.*

![Drawdown of the across-seed mean portfolio vs benchmark.](figures/drawdown.png)
*Drawdown of the across-seed mean portfolio vs benchmark.*

![Daily target allocation of dirichlet_twin (seed 0).](figures/weights.png)
*Daily target allocation of dirichlet_twin (seed 0).*

![Across-seed distribution of stitched OOS Sharpe.](figures/seed_distribution.png)
*Across-seed distribution of stitched OOS Sharpe.*

![Per-fold test Sharpe (mean ± std across seeds).](figures/fold_bars.png)
*Per-fold test Sharpe (mean ± std across seeds).*

## Training diagnostics

![Training curves (mean with min–max band across fold × seed runs).](figures/training.png)
*Training curves (mean with min–max band across fold × seed runs).*

## Rule-based baselines

**Baselines on the identical stitched test windows, identical cost model (net of costs)**

| Strategy | AnnRet | Vol | Sharpe | Sortino | Calmar | MaxDD | AnnTurn | CostDrag |
|---|---|---|---|---|---|---|---|---|
| equal_weight_buy_hold | 3.7% | 15.6% | 0.31 | 0.44 | 0.24 | -15.4% | 1.9 | 0.2% |
| equal_weight_rebalanced | 4.3% | 15.4% | 0.35 | 0.50 | 0.29 | -15.1% | 2.3 | 0.2% |
| inverse_volatility | 5.6% | 12.6% | 0.49 | 0.72 | 0.47 | -11.7% | 3.1 | 0.3% |
| naive_mean_variance | 6.3% | 17.9% | 0.43 | 0.60 | 0.54 | -11.5% | 7.1 | 0.8% |
| random_policy | -11.1% | 14.9% | -0.72 | -1.01 | -0.62 | -18.0% | 241.9 | 24.3% |
| sixty_forty | -1.3% | 15.7% | -0.01 | -0.01 | -0.07 | -17.8% | 2.2 | 0.2% |
| spy_buy_hold | 1.5% | 26.9% | 0.19 | 0.29 | 0.06 | -26.7% | 1.9 | 0.2% |
| tsmom | 6.0% | 16.7% | 0.43 | 0.59 | 0.50 | -11.9% | 7.1 | 0.8% |

## Per-fold detail

**Test Sharpe by walk-forward fold (mean ± std across seeds)**

| Variant | fold 2 |
|---|---|
| dirichlet_twin | 0.40 ± 0.01 |
| gaussian_tqc | 0.40 ± 0.00 |
| entropy_off | 0.10 ± 0.18 |
| offset_2 | 0.42 ± 0.01 |
| cost_20bps | 0.38 ± 0.01 |
| window_20 | 0.40 ± 0.05 |

## Limitations

The committed data snapshot is synthetic (no market-data egress in the build environment); all numbers validate the methodology and pipeline rather than live-market performance. Regenerate with real data via <code>fetch-data</code> and rerun the matrix to refresh this report.
