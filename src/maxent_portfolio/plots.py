"""Publication-style matplotlib figures for the report generator (Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import ensure_dir

VARIANT_COLORS = ["#1f6feb", "#d1242f", "#1a7f37", "#8250df", "#bf8700"]
BENCHMARK_COLOR = "#57606a"

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 120,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def _save(fig: plt.Figure, destination: Path) -> Path:
    ensure_dir(destination.parent)
    fig.tight_layout()
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def equity_curves(
    variant_series: dict[str, dict[str, pd.Series]],
    benchmark_series: dict[str, pd.Series],
    destination: Path,
) -> Path:
    """Net equity curves: per-seed thin lines + across-seed mean bold, benchmarks dashed."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (variant, by_seed) in enumerate(variant_series.items()):
        color = VARIANT_COLORS[i % len(VARIANT_COLORS)]
        aligned = pd.concat(by_seed.values(), axis=1)
        for column in aligned.columns:
            ax.plot((1.0 + aligned[column].fillna(0.0)).cumprod(), color=color, alpha=0.25, linewidth=0.7)
        mean_series = aligned.mean(axis=1)
        ax.plot((1.0 + mean_series.fillna(0.0)).cumprod(), color=color, linewidth=1.8, label=variant)
    for j, (name, series) in enumerate(benchmark_series.items()):
        ax.plot(
            (1.0 + series.fillna(0.0)).cumprod(),
            color=BENCHMARK_COLOR,
            linewidth=1.1,
            linestyle=["--", ":", "-."][j % 3],
            label=name,
        )
    ax.set_ylabel("Net equity (growth of $1)")
    ax.set_title("Stitched out-of-sample net equity")
    ax.legend(loc="upper left", ncols=2)
    return _save(fig, destination)


def drawdown_curves(series_by_name: dict[str, pd.Series], destination: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    palette = VARIANT_COLORS + [BENCHMARK_COLOR]
    for i, (name, series) in enumerate(series_by_name.items()):
        equity = (1.0 + series.fillna(0.0)).cumprod()
        drawdown = equity / equity.cummax() - 1.0
        ax.plot(drawdown, linewidth=1.2, label=name, color=palette[i % len(palette)])
    ax.set_ylabel("Drawdown")
    ax.set_title("Out-of-sample drawdown")
    ax.legend(loc="lower left", ncols=2)
    return _save(fig, destination)


def weight_area_chart(timeseries: pd.DataFrame, destination: Path, title: str) -> Path:
    weight_columns = [column for column in timeseries.columns if column.startswith("weight_")]
    weights = timeseries[weight_columns].clip(lower=0.0)
    weights = weights.div(weights.sum(axis=1), axis=0).fillna(0.0)
    labels = [column.removeprefix("weight_") for column in weight_columns]

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    colormap = plt.get_cmap("tab20")
    ax.stackplot(
        weights.index,
        [weights[column].to_numpy() for column in weight_columns],
        labels=labels,
        colors=[colormap(i / max(1, len(labels) - 1)) for i in range(len(labels))],
        alpha=0.9,
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Allocation")
    ax.set_title(title)
    ax.legend(loc="upper left", ncols=min(6, len(labels)), fontsize=7)
    return _save(fig, destination)


def training_curves(
    frames_by_variant: dict[str, list[pd.DataFrame]],
    destination: Path,
    columns: tuple[str, ...] = ("episode_reward", "critic_loss", "entropy", "alpha"),
) -> Path:
    present = [
        column
        for column in columns
        if any(column in frame.columns for frames in frames_by_variant.values() for frame in frames)
    ]
    fig, axes = plt.subplots(1, len(present), figsize=(2.9 * len(present), 2.8), squeeze=False)
    for i, (variant, frames) in enumerate(frames_by_variant.items()):
        color = VARIANT_COLORS[i % len(VARIANT_COLORS)]
        for j, column in enumerate(present):
            ax = axes[0][j]
            series = [frame[column] for frame in frames if column in frame.columns]
            if not series:
                continue
            stacked = pd.concat(series, axis=1)
            mean = stacked.mean(axis=1)
            ax.plot(mean.index, mean, color=color, linewidth=1.4, label=variant)
            ax.fill_between(stacked.index, stacked.min(axis=1), stacked.max(axis=1), color=color, alpha=0.15)
            ax.set_title(column, fontsize=9)
            ax.set_xlabel("episode", fontsize=8)
    axes[0][0].legend(fontsize=8)
    return _save(fig, destination)


def seed_distribution(sharpes_by_variant: dict[str, list[float]], destination: Path) -> Path:
    fig, ax = plt.subplots(figsize=(1.6 + 1.4 * len(sharpes_by_variant), 3.2))
    names = list(sharpes_by_variant)
    values = [sharpes_by_variant[name] for name in names]
    ax.boxplot(values, tick_labels=names, showmeans=True)
    for i, per_seed in enumerate(values, start=1):
        jitter = (np.random.default_rng(0).random(len(per_seed)) - 0.5) * 0.12
        ax.scatter(np.full(len(per_seed), i) + jitter, per_seed, s=18, alpha=0.8, color="#1f6feb")
    ax.set_ylabel("Stitched OOS Sharpe (net)")
    ax.set_title("Across-seed distribution")
    return _save(fig, destination)


def fold_bars(
    fold_stats: dict[str, dict[str, dict[str, float]]],
    destination: Path,
    metric_label: str = "sharpe",
) -> Path:
    """fold_stats: variant -> fold -> {mean, std}."""
    variants = list(fold_stats)
    folds = sorted({fold for stats in fold_stats.values() for fold in stats}, key=int)
    width = 0.8 / max(1, len(variants))

    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    for i, variant in enumerate(variants):
        means = [fold_stats[variant].get(fold, {}).get("mean", np.nan) for fold in folds]
        stds = [fold_stats[variant].get(fold, {}).get("std", 0.0) for fold in folds]
        positions = np.arange(len(folds)) + (i - (len(variants) - 1) / 2.0) * width
        ax.bar(
            positions,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=variant,
            color=VARIANT_COLORS[i % len(VARIANT_COLORS)],
            alpha=0.9,
        )
    ax.set_xticks(np.arange(len(folds)))
    ax.set_xticklabels([f"fold {fold}" for fold in folds])
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel(f"Test {metric_label} (mean ± std across seeds)")
    ax.set_title("Per-fold performance")
    ax.legend()
    return _save(fig, destination)
