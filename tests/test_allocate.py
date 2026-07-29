"""Allocate-CLI tests, built on the shared mini matrix (slow)."""

from __future__ import annotations

import numpy as np
import pytest

from maxent_portfolio.allocate import format_allocation, generate_allocation


@pytest.fixture(scope="session")
def trained_checkpoint(mini_matrix):
    return mini_matrix["root"] / "meacd" / "fold0" / "seed0" / "checkpoints" / "best_validation.pt"


@pytest.mark.slow
def test_allocation_is_on_simplex_with_expected_universe(trained_checkpoint):
    allocation = generate_allocation(trained_checkpoint)

    weights = allocation["weights"]
    assert set(weights) == {"SPY", "QQQ", "TLT", "CASH"}
    values = np.array(list(weights.values()))
    assert np.isclose(values.sum(), 1.0, atol=1e-4)
    assert (values >= 0.0).all()
    assert allocation["universe"] == ["SPY", "QQQ", "TLT"]
    assert allocation["policy_type"] == "dirichlet"
    assert len(allocation["checkpoint_sha256"]) == 64
    # synthetic-era data is years old relative to "today" -> stale warning fires
    assert any("days old" in warning for warning in allocation["warnings"])

    text = format_allocation(allocation)
    assert "CASH" in text and "%" in text


@pytest.mark.slow
def test_allocation_respects_as_of_and_holdings(trained_checkpoint):
    baseline = generate_allocation(trained_checkpoint, as_of="2020-10-01")
    assert baseline["as_of"] <= "2020-10-01"

    with_holdings = generate_allocation(
        trained_checkpoint, as_of="2020-10-01", holdings={"SPY": 0.5, "QQQ": 0.3, "TLT": 0.1, "CASH": 0.1}
    )
    values = np.array(list(with_holdings["weights"].values()))
    assert np.isclose(values.sum(), 1.0, atol=1e-4)


@pytest.mark.slow
def test_allocation_rejects_too_early_as_of(trained_checkpoint):
    with pytest.raises(ValueError):
        generate_allocation(trained_checkpoint, as_of="2019-01-01")
