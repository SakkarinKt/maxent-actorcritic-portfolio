# MaxEnt Actor-Critic Portfolio — headline campaign (Dirichlet+TQC vs vanilla SAC)

Generated 2026-07-29 07:55 UTC from <code>runs/headline</code>. Variants: meacd, vanilla; seeds: [0, 1, 2]; walk-forward folds: [0, 1, 2, 3, 4]. All performance is net of transaction costs, on held-out test windows only, with the best-validation checkpoint per (fold, seed) applied exactly once. Primary benchmark: equal_weight_rebalanced.

Data: vendored snapshot, source <code>synthetic</code>, 2010-01-01 to 2024-12-31, 3913 rows, fetched 2026-07-29T05:58:26.175746+00:00. <strong>NOTE: this snapshot is SYNTHETIC</strong> (correlated regime-switching GBM; see data/vendored/SYNTHETIC_NOTICE.md). Numbers demonstrate the pipeline, not real-market performance; rerun fetch-data with network access for real data.

## Headline results

**Stitched out-of-sample performance (test windows concatenated per seed; mean across seeds unless noted)**

| Variant | AnnRet | Vol | Sharpe (per-seed) | Ensemble Sharpe [95% CI] | Sortino | Calmar | MaxDD | CVaR5 | AnnTurn | CostDrag | PSR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| meacd | -2.8% | 12.3% | -0.17 ± 0.05 | -0.17 [-0.97, 0.62] | -0.24 | -0.10 | -27.5% | -1.8% | 15.4 | 1.5% | 0.44 |
| vanilla | -2.5% | 11.9% | -0.15 ± 0.02 | -0.16 [-0.93, 0.65] | -0.22 | -0.09 | -27.1% | -1.8% | 14.5 | 1.4% | 0.45 |

Paired comparison (meacd − vanilla, per-(fold, seed) test sharpe): mean Δ = -0.020, 95% bootstrap CI [-0.144, 0.082] (15 pairs; P(Δ>0) = 0.40). The interval includes zero.

## Equity, drawdown, and allocations

![Net equity, stitched across walk-forward test windows.](figures/equity.png)
*Net equity, stitched across walk-forward test windows.*

![Drawdown of the across-seed mean portfolio vs benchmark.](figures/drawdown.png)
*Drawdown of the across-seed mean portfolio vs benchmark.*

![Daily target allocation of meacd (seed 0).](figures/weights.png)
*Daily target allocation of meacd (seed 0).*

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
| equal_weight_buy_hold | -1.7% | 12.9% | -0.07 | -0.10 | -0.06 | -28.4% | 1.9 | 0.2% |
| equal_weight_rebalanced | -2.2% | 13.0% | -0.11 | -0.15 | -0.08 | -28.8% | 2.3 | 0.2% |
| inverse_volatility | -1.8% | 10.5% | -0.12 | -0.17 | -0.08 | -22.4% | 3.1 | 0.3% |
| naive_mean_variance | -3.2% | 11.9% | -0.21 | -0.28 | -0.13 | -23.8% | 7.1 | 0.7% |
| random_policy | -22.2% | 12.6% | -1.93 | -2.65 | -0.30 | -73.0% | 242.1 | 21.3% |
| sixty_forty | 0.5% | 13.0% | 0.11 | 0.15 | 0.02 | -23.7% | 2.3 | 0.2% |
| spy_buy_hold | -2.1% | 22.1% | 0.02 | 0.02 | -0.05 | -44.6% | 1.9 | 0.2% |
| tsmom | 2.4% | 13.0% | 0.24 | 0.32 | 0.14 | -16.4% | 6.8 | 0.7% |

## Per-fold detail

**Test Sharpe by walk-forward fold (mean ± std across seeds)**

| Variant | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| meacd | -0.03 ± 0.03 | 0.26 ± 0.29 | 0.43 ± 0.04 | -0.01 ± 0.09 | -1.83 ± 0.00 |
| vanilla | -0.18 ± 0.17 | 0.51 ± 0.07 | 0.41 ± 0.06 | 0.09 ± 0.02 | -1.92 ± 0.07 |

## Limitations

The committed data snapshot is synthetic (no market-data egress in the build environment); all numbers validate the methodology and pipeline rather than live-market performance. Regenerate with real data via <code>fetch-data</code> and rerun the matrix to refresh this report.
