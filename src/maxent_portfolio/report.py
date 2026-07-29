"""Paper-style report generation from matrix (or single-run) outputs.

Consumes the timeseries CSVs persisted by training/evaluation and the matrix
``aggregate.json``; emits ``report.md`` (relative figure links), a fully
self-contained ``report.html`` (base64-embedded PNGs, no external assets), and
``tables/*.tex`` exports for future paper use.
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import plots
from .log import get_logger
from .metrics import compute_metrics
from .utils import ensure_dir

logger = get_logger(__name__)

Block = dict


def _heading(level: int, text: str) -> Block:
    return {"kind": "heading", "level": level, "text": text}


def _paragraph(text: str) -> Block:
    return {"kind": "paragraph", "text": text}


def _table(slug: str, caption: str, headers: list[str], rows: list[list[str]]) -> Block:
    return {"kind": "table", "slug": slug, "caption": caption, "headers": headers, "rows": rows}


def _figure(path: Path, caption: str) -> Block:
    return {"kind": "figure", "path": path, "caption": caption}


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _mean_std(values: list[float]) -> str:
    series = pd.Series(values, dtype=float)
    return f"{series.mean():.2f} ± {series.std(ddof=0):.2f}"


# ---------------------------------------------------------------------------
# renderers


def render_markdown(blocks: list[Block], output_dir: Path) -> str:
    lines: list[str] = []
    for block in blocks:
        if block["kind"] == "heading":
            lines.append("#" * block["level"] + " " + block["text"])
        elif block["kind"] == "paragraph":
            lines.append(block["text"])
        elif block["kind"] == "figure":
            relative = block["path"].relative_to(output_dir)
            lines.append(f"![{block['caption']}]({relative.as_posix()})")
            lines.append(f"*{block['caption']}*")
        elif block["kind"] == "table":
            lines.append(f"**{block['caption']}**")
            lines.append("")
            lines.append("| " + " | ".join(block["headers"]) + " |")
            lines.append("|" + "|".join(["---"] * len(block["headers"])) + "|")
            lines.extend("| " + " | ".join(row) + " |" for row in block["rows"])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


_HTML_STYLE = """
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #1f2328; }
h1 { border-bottom: 2px solid #d0d7de; padding-bottom: .3rem; }
h2 { border-bottom: 1px solid #d0d7de; padding-bottom: .2rem; margin-top: 2rem; }
table { border-collapse: collapse; margin: 1rem 0; font-size: 0.85rem; }
th, td { border: 1px solid #d0d7de; padding: 4px 8px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #f6f8fa; }
img { max-width: 100%; height: auto; margin-top: .5rem; }
figcaption { color: #57606a; font-size: .8rem; margin-bottom: 1rem; }
"""


def render_html(blocks: list[Block], title: str) -> str:
    parts = [
        "<!DOCTYPE html>",
        "<html><head><meta charset='utf-8'>",
        f"<title>{title}</title>",
        f"<style>{_HTML_STYLE}</style>",
        "</head><body>",
    ]
    for block in blocks:
        if block["kind"] == "heading":
            parts.append(f"<h{block['level']}>{block['text']}</h{block['level']}>")
        elif block["kind"] == "paragraph":
            parts.append(f"<p>{block['text']}</p>")
        elif block["kind"] == "figure":
            encoded = base64.b64encode(block["path"].read_bytes()).decode("ascii")
            parts.append("<figure>")
            parts.append(f"<img src='data:image/png;base64,{encoded}' alt='{block['caption']}'>")
            parts.append(f"<figcaption>{block['caption']}</figcaption>")
            parts.append("</figure>")
        elif block["kind"] == "table":
            parts.append(f"<p><strong>{block['caption']}</strong></p>")
            parts.append("<table><thead><tr>")
            parts.extend(f"<th>{header}</th>" for header in block["headers"])
            parts.append("</tr></thead><tbody>")
            for row in block["rows"]:
                parts.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
            parts.append("</tbody></table>")
    parts.append("</body></html>")
    return "\n".join(parts)


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("±", r"$\pm$")
        .replace("Δ", r"$\Delta$")
    )


def write_tex_tables(blocks: list[Block], tables_dir: Path) -> list[Path]:
    ensure_dir(tables_dir)
    written = []
    for block in blocks:
        if block["kind"] != "table":
            continue
        column_spec = "l" + "r" * (len(block["headers"]) - 1)
        lines = [
            f"% {block['caption']}",
            f"\\begin{{tabular}}{{{column_spec}}}",
            " & ".join(_tex_escape(header) for header in block["headers"]) + r" \\",
            r"\hline",
        ]
        lines.extend(" & ".join(_tex_escape(cell) for cell in row) + r" \\" for row in block["rows"])
        lines.append(r"\end{tabular}")
        path = tables_dir / f"{block['slug']}.tex"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# data loading helpers


def _stitched_agent_series(matrix_dir: Path, variant: str, folds: list[int], seed: int) -> pd.Series | None:
    frames = []
    for fold in folds:
        path = matrix_dir / variant / f"fold{fold}" / f"seed{seed}" / "eval" / "test_timeseries.csv"
        if path.exists():
            frames.append(pd.read_csv(path, index_col=0, parse_dates=True))
    if not frames:
        return None
    return pd.concat(frames).sort_index()["net_return"]


def _stitched_agent_frame(matrix_dir: Path, variant: str, folds: list[int], seed: int) -> pd.DataFrame | None:
    frames = []
    for fold in folds:
        path = matrix_dir / variant / f"fold{fold}" / f"seed{seed}" / "eval" / "test_timeseries.csv"
        if path.exists():
            frames.append(pd.read_csv(path, index_col=0, parse_dates=True))
    if not frames:
        return None
    return pd.concat(frames).sort_index()


def _stitched_benchmarks(matrix_dir: Path, variant: str, folds: list[int], seed: int) -> dict[str, pd.DataFrame]:
    by_name: dict[str, list[pd.DataFrame]] = {}
    for fold in folds:
        bench_dir = matrix_dir / variant / f"fold{fold}" / f"seed{seed}" / "eval" / "benchmarks"
        if not bench_dir.exists():
            continue
        for path in sorted(bench_dir.glob("*.csv")):
            by_name.setdefault(path.stem, []).append(pd.read_csv(path, index_col=0, parse_dates=True))
    return {name: pd.concat(frames).sort_index() for name, frames in by_name.items()}


def _training_frames(matrix_dir: Path, variant: str, folds: list[int], seeds: list[int]) -> list[pd.DataFrame]:
    frames = []
    for fold in folds:
        for seed in seeds:
            path = matrix_dir / variant / f"fold{fold}" / f"seed{seed}" / "training_metrics.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
    return frames


def _data_provenance(matrix_dir: Path, aggregate: dict) -> tuple[str, bool]:
    """Return (provenance sentence, is_synthetic)."""
    for variant in aggregate.get("variants", []):
        for fold in aggregate.get("folds", []):
            for seed in aggregate.get("seeds", []):
                config_path = matrix_dir / variant / f"fold{fold}" / f"seed{seed}" / "config.json"
                if not config_path.exists():
                    continue
                config = json.loads(config_path.read_text(encoding="utf-8"))
                data_cfg = config.get("data", {})
                if data_cfg.get("provider") != "vendored":
                    return (f"Data provider: {data_cfg.get('provider', 'unknown')}.", False)
                metadata_path = Path(data_cfg.get("vendored_dir", "data/vendored")) / "METADATA.json"
                if metadata_path.exists():
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    synthetic = bool(metadata.get("synthetic", False))
                    sentence = (
                        f"Data: vendored snapshot, source <code>{metadata.get('source')}</code>, "
                        f"{metadata.get('start')} to {metadata.get('end')}, {metadata.get('rows')} rows, "
                        f"fetched {metadata.get('fetched_at', 'n/a')}."
                    )
                    if synthetic:
                        sentence += (
                            " <strong>NOTE: this snapshot is SYNTHETIC</strong> (correlated regime-switching "
                            "GBM; see data/vendored/SYNTHETIC_NOTICE.md). Numbers demonstrate the pipeline, "
                            "not real-market performance; rerun fetch-data with network access for real data."
                        )
                    return sentence, synthetic
                return ("Data: vendored snapshot (metadata missing).", False)
    return ("Data provenance unavailable.", False)


# ---------------------------------------------------------------------------
# matrix report


HEADLINE_COLUMNS = [
    "Variant",
    "AnnRet",
    "Vol",
    "Sharpe (per-seed)",
    "Ensemble Sharpe [95% CI]",
    "Sortino",
    "Calmar",
    "MaxDD",
    "CVaR5",
    "AnnTurn",
    "CostDrag",
    "PSR",
]


def generate_matrix_report(matrix_dir: str | Path, output_dir: str | Path, title: str | None = None) -> Path:
    matrix_dir = Path(matrix_dir)
    output_dir = ensure_dir(output_dir)
    figures_dir = output_dir / "figures"
    aggregate_path = matrix_dir / "aggregate.json"
    if not aggregate_path.exists():
        raise FileNotFoundError(f"{aggregate_path} not found — run `matrix` (or --summarize-only) first")
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))

    variants: list[str] = aggregate["variants"]
    seeds: list[int] = aggregate["seeds"]
    folds: list[int] = aggregate["folds"]
    benchmark_name = (aggregate.get("benchmark") or {}).get("name", "equal_weight_rebalanced")
    title = title or f"MaxEnt Actor-Critic Portfolio — {aggregate['matrix']} results"

    blocks: list[Block] = [_heading(1, title)]
    provenance, is_synthetic = _data_provenance(matrix_dir, aggregate)
    blocks.append(
        _paragraph(
            f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} from <code>{matrix_dir}</code>. "
            f"Variants: {', '.join(variants)}; seeds: {seeds}; walk-forward folds: {folds}. "
            f"All performance is net of transaction costs, on held-out test windows only, with the best-"
            f"validation checkpoint per (fold, seed) applied exactly once. Primary benchmark: {benchmark_name}."
        )
    )
    blocks.append(_paragraph(provenance))

    # headline table from stitched summaries
    stitched = aggregate.get("stitched", {})
    headline_rows = []
    for variant in variants:
        summary = stitched.get(variant)
        if not summary:
            continue
        per_seed = list(summary["per_seed"].values())

        def mean_of(key: str, metrics_list: list[dict] = per_seed) -> float:
            return float(pd.Series([metric[key] for metric in metrics_list]).mean())

        ci_low, ci_high = summary["ensemble_sharpe_ci95"]
        headline_rows.append(
            [
                variant,
                _pct(mean_of("annualized_return")),
                _pct(mean_of("volatility")),
                _mean_std([metric["sharpe"] for metric in per_seed]),
                f"{summary['ensemble_sharpe']:.2f} [{ci_low:.2f}, {ci_high:.2f}]",
                _num(mean_of("sortino")),
                _num(mean_of("calmar")),
                _pct(mean_of("max_drawdown")),
                _pct(mean_of("cvar_5")),
                _num(mean_of("annual_turnover"), 1),
                _pct(mean_of("cost_drag")) if "cost_drag" in per_seed[0] else "n/a",
                _num(summary["ensemble_psr_vs_benchmark"]),
            ]
        )
    blocks.append(_heading(2, "Headline results"))
    blocks.append(
        _table(
            "headline",
            "Stitched out-of-sample performance (test windows concatenated per seed; mean across seeds unless noted)",
            HEADLINE_COLUMNS,
            headline_rows,
        )
    )

    comparison = aggregate.get("paired_comparison")
    if comparison:
        direction = "excludes" if comparison["ci_low"] > 0 or comparison["ci_high"] < 0 else "includes"
        blocks.append(
            _paragraph(
                f"Paired comparison ({comparison['variant_a']} − {comparison['variant_b']}, "
                f"per-(fold, seed) test {comparison['metric']}): mean Δ = {comparison['mean']:.3f}, "
                f"95% bootstrap CI [{comparison['ci_low']:.3f}, {comparison['ci_high']:.3f}] "
                f"({comparison['n_pairs']} pairs; P(Δ>0) = {comparison['prob_positive']:.2f}). "
                f"The interval {direction} zero."
            )
        )

    # figures
    variant_series: dict[str, dict[str, pd.Series]] = {}
    for variant in variants:
        by_seed = {}
        for seed in seeds:
            series = _stitched_agent_series(matrix_dir, variant, folds, seed)
            if series is not None:
                by_seed[f"seed{seed}"] = series
        if by_seed:
            variant_series[variant] = by_seed

    benchmarks = _stitched_benchmarks(matrix_dir, variants[0], folds, seeds[0]) if variants else {}
    highlight_benchmarks = {
        name: frame["net_return"]
        for name, frame in benchmarks.items()
        if name in (benchmark_name, "spy_buy_hold", "sixty_forty")
    }

    blocks.append(_heading(2, "Equity, drawdown, and allocations"))
    if variant_series:
        figure_path = plots.equity_curves(variant_series, highlight_benchmarks, figures_dir / "equity.png")
        blocks.append(_figure(figure_path, "Net equity, stitched across walk-forward test windows."))

        drawdown_inputs = {
            variant: pd.concat(by_seed.values(), axis=1).mean(axis=1) for variant, by_seed in variant_series.items()
        }
        if benchmark_name in highlight_benchmarks:
            drawdown_inputs[benchmark_name] = highlight_benchmarks[benchmark_name]
        figure_path = plots.drawdown_curves(drawdown_inputs, figures_dir / "drawdown.png")
        blocks.append(_figure(figure_path, "Drawdown of the across-seed mean portfolio vs benchmark."))

    first_frame = _stitched_agent_frame(matrix_dir, variants[0], folds, seeds[0]) if variants else None
    if first_frame is not None:
        figure_path = plots.weight_area_chart(
            first_frame, figures_dir / "weights.png", f"{variants[0]} allocation over test windows (seed {seeds[0]})"
        )
        blocks.append(_figure(figure_path, f"Daily target allocation of {variants[0]} (seed {seeds[0]})."))

    sharpes_by_variant = {
        variant: [metric["sharpe"] for metric in stitched[variant]["per_seed"].values()]
        for variant in variants
        if variant in stitched
    }
    if sharpes_by_variant:
        figure_path = plots.seed_distribution(sharpes_by_variant, figures_dir / "seed_distribution.png")
        blocks.append(_figure(figure_path, "Across-seed distribution of stitched OOS Sharpe."))

    fold_stats = {
        variant: {
            fold: stats.get("sharpe", {}) for fold, stats in aggregate["per_variant_fold"].get(variant, {}).items()
        }
        for variant in variants
    }
    if any(fold_stats.values()):
        figure_path = plots.fold_bars(fold_stats, figures_dir / "fold_bars.png")
        blocks.append(_figure(figure_path, "Per-fold test Sharpe (mean ± std across seeds)."))

    training_by_variant = {variant: _training_frames(matrix_dir, variant, folds, seeds) for variant in variants}
    training_by_variant = {variant: frames for variant, frames in training_by_variant.items() if frames}
    if training_by_variant:
        blocks.append(_heading(2, "Training diagnostics"))
        figure_path = plots.training_curves(training_by_variant, figures_dir / "training.png")
        blocks.append(_figure(figure_path, "Training curves (mean with min–max band across fold × seed runs)."))

    # baseline table
    if benchmarks:
        baseline_rows = []
        for name, frame in sorted(benchmarks.items()):
            metrics = compute_metrics(
                frame["net_return"].to_numpy(),
                frame["turnover"].to_numpy(),
                gross_returns=frame["gross_return"].to_numpy(),
            )
            baseline_rows.append(
                [
                    name,
                    _pct(metrics["annualized_return"]),
                    _pct(metrics["volatility"]),
                    _num(metrics["sharpe"]),
                    _num(metrics["sortino"]),
                    _num(metrics["calmar"]),
                    _pct(metrics["max_drawdown"]),
                    _num(metrics["annual_turnover"], 1),
                    _pct(metrics["cost_drag"]),
                ]
            )
        blocks.append(_heading(2, "Rule-based baselines"))
        blocks.append(
            _table(
                "baselines",
                "Baselines on the identical stitched test windows, identical cost model (net of costs)",
                ["Strategy", "AnnRet", "Vol", "Sharpe", "Sortino", "Calmar", "MaxDD", "AnnTurn", "CostDrag"],
                baseline_rows,
            )
        )

    # per-fold table
    per_fold_rows = []
    for variant in variants:
        row = [variant]
        for fold in folds:
            stats = aggregate["per_variant_fold"].get(variant, {}).get(str(fold), {}).get("sharpe")
            row.append(f"{stats['mean']:.2f} ± {stats['std']:.2f}" if stats else "—")
        per_fold_rows.append(row)
    blocks.append(_heading(2, "Per-fold detail"))
    blocks.append(
        _table(
            "per_fold",
            "Test Sharpe by walk-forward fold (mean ± std across seeds)",
            ["Variant", *[f"fold {fold}" for fold in folds]],
            per_fold_rows,
        )
    )

    if is_synthetic:
        blocks.append(_heading(2, "Limitations"))
        blocks.append(
            _paragraph(
                "The committed data snapshot is synthetic (no market-data egress in the build environment); "
                "all numbers validate the methodology and pipeline rather than live-market performance. "
                "Regenerate with real data via <code>fetch-data</code> and rerun the matrix to refresh "
                "this report."
            )
        )

    markdown = render_markdown(blocks, output_dir)
    (output_dir / "report.md").write_text(markdown, encoding="utf-8")
    html = render_html(blocks, title)
    (output_dir / "report.html").write_text(html, encoding="utf-8")
    write_tex_tables(blocks, output_dir / "tables")
    logger.info("Report written to %s", output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# single-run report


def generate_run_report(run_dir: str | Path, output_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    output_dir = ensure_dir(output_dir)
    figures_dir = output_dir / "figures"
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    name = config["experiment"]["name"]

    blocks: list[Block] = [_heading(1, f"Run report — {name}")]
    blocks.append(
        _paragraph(
            f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} from <code>{run_dir}</code>. "
            f"Policy: {config['agent']['policy_type']}, critics: {config['agent']['critic_type']}, "
            f"seed {config['experiment']['seed']}, best episode {results.get('best_episode')}."
        )
    )

    metric_keys = ["annualized_return", "volatility", "sharpe", "sortino", "calmar", "max_drawdown", "annual_turnover"]
    split_rows = []
    for split in ("validation", "test"):
        metrics = results.get(split, {})
        split_rows.append(
            [split]
            + [
                _pct(metrics[key]) if key in ("annualized_return", "volatility", "max_drawdown") else _num(metrics[key])
                for key in metric_keys
                if key in metrics
            ]
        )
    blocks.append(
        _table(
            "run_metrics",
            "Net-of-cost performance of the best-validation checkpoint",
            ["Split", "AnnRet", "Vol", "Sharpe", "Sortino", "Calmar", "MaxDD", "AnnTurn"],
            split_rows,
        )
    )

    benchmark_rows = [
        [name_, _num(metrics.get("sharpe", float("nan"))), _pct(metrics.get("max_drawdown", float("nan")))]
        for name_, metrics in sorted(results.get("benchmarks_test", {}).items())
    ]
    if benchmark_rows:
        blocks.append(
            _table(
                "run_benchmarks", "Benchmarks on the same test dates", ["Strategy", "Sharpe", "MaxDD"], benchmark_rows
            )
        )

    test_path = run_dir / "eval" / "test_timeseries.csv"
    if test_path.exists():
        frame = pd.read_csv(test_path, index_col=0, parse_dates=True)
        benchmarks_dir = run_dir / "eval" / "benchmarks"
        benchmark_series = {
            path.stem: pd.read_csv(path, index_col=0, parse_dates=True)["net_return"]
            for path in sorted(benchmarks_dir.glob("*.csv"))
        }
        figure_path = plots.equity_curves(
            {name: {"run": frame["net_return"]}}, benchmark_series, figures_dir / "equity.png"
        )
        blocks.append(_figure(figure_path, "Net equity on the test split."))
        figure_path = plots.weight_area_chart(frame, figures_dir / "weights.png", f"{name} test allocation")
        blocks.append(_figure(figure_path, "Daily target allocation on the test split."))

    training_path = run_dir / "training_metrics.csv"
    if training_path.exists():
        figure_path = plots.training_curves({name: [pd.read_csv(training_path)]}, figures_dir / "training.png")
        blocks.append(_figure(figure_path, "Training curves."))

    markdown = render_markdown(blocks, output_dir)
    (output_dir / "report.md").write_text(markdown, encoding="utf-8")
    (output_dir / "report.html").write_text(render_html(blocks, f"Run report — {name}"), encoding="utf-8")
    write_tex_tables(blocks, output_dir / "tables")
    logger.info("Report written to %s", output_dir)
    return output_dir
