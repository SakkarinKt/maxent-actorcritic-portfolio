"""Report-generation tests (slow, built on the shared mini matrix)."""

from __future__ import annotations

import shutil

import pytest

from maxent_portfolio.report import generate_matrix_report, generate_run_report


@pytest.mark.slow
def test_matrix_report_outputs(mini_matrix, tmp_path):
    output = generate_matrix_report(mini_matrix["root"], tmp_path / "report")

    assert (output / "report.md").exists()
    assert (output / "report.html").exists()
    assert (output / "figures" / "equity.png").exists()
    assert (output / "figures" / "seed_distribution.png").exists()
    assert (output / "tables" / "headline.tex").exists()
    assert (output / "tables" / "baselines.tex").exists()

    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "meacd" in markdown
    assert "vanilla" in markdown
    assert "Paired comparison" in markdown

    html = (output / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html
    assert "src='http" not in html and 'src="http' not in html  # fully self-contained

    tex = (output / "tables" / "headline.tex").read_text(encoding="utf-8")
    assert tex.startswith("% ")
    assert "\\begin{tabular}" in tex
    assert "meacd" in tex


@pytest.mark.slow
def test_matrix_report_survives_missing_seed(mini_matrix, tmp_path):
    root_copy = tmp_path / "matrix_copy"
    shutil.copytree(mini_matrix["root"], root_copy)
    shutil.rmtree(root_copy / "vanilla" / "fold0" / "seed1")

    output = generate_matrix_report(root_copy, tmp_path / "report_partial")
    assert (output / "report.html").exists()


@pytest.mark.slow
def test_single_run_report(mini_matrix, tmp_path):
    run_dir = mini_matrix["root"] / "meacd" / "fold0" / "seed0"
    output = generate_run_report(run_dir, tmp_path / "run_report")

    assert (output / "report.md").exists()
    assert (output / "report.html").exists()
    assert (output / "figures" / "equity.png").exists()
    assert (output / "tables" / "run_metrics.tex").exists()
