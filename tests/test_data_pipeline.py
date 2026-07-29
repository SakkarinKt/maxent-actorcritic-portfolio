"""Phase 2 data pipeline tests: correlated synthetic, walk-forward, vendored provider."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxent_portfolio.data import (
    build_correlation_matrix,
    generate_synthetic_prices,
    prepare_dataset,
    walk_forward_splits,
)
from maxent_portfolio.data_vendor import UNIVERSE_10, build_synthetic_snapshot, calibrated_correlation, vendor_data
from maxent_portfolio.schema import validate_config


def test_correlated_synthetic_realizes_target_correlation():
    prices = generate_synthetic_prices(
        tickers=["A", "B"],
        start_date="2015-01-01",
        periods=3000,
        annual_drift=[0.05, 0.05],
        annual_volatility=[0.2, 0.2],
        seed=11,
        correlation=0.8,
    )
    realized = prices.pct_change().dropna().corr().iloc[0, 1]
    assert realized > 0.7

    uncorrelated = generate_synthetic_prices(
        tickers=["A", "B"],
        start_date="2015-01-01",
        periods=3000,
        annual_drift=[0.05, 0.05],
        annual_volatility=[0.2, 0.2],
        seed=11,
    )
    assert abs(uncorrelated.pct_change().dropna().corr().iloc[0, 1]) < 0.2


def test_invalid_correlation_matrix_rejected():
    with pytest.raises(ValueError):
        build_correlation_matrix([[1.0, 0.9], [0.5, 1.0]], 2)  # asymmetric
    with pytest.raises(ValueError):
        build_correlation_matrix([[1.0, 1.5], [1.5, 1.0]], 2)  # not PSD


def test_regime_switching_raises_realized_volatility():
    kwargs = dict(
        tickers=["A"],
        start_date="2015-01-01",
        periods=2500,
        annual_drift=[0.05],
        annual_volatility=[0.15],
        seed=3,
    )
    calm = generate_synthetic_prices(**kwargs)
    stormy = generate_synthetic_prices(
        **kwargs,
        regimes={"stay_prob": [0.95, 0.95], "drift_multiplier": [1.0, -1.0], "vol_multiplier": [1.0, 3.0]},
    )
    vol_calm = calm.pct_change().std().iloc[0]
    vol_stormy = stormy.pct_change().std().iloc[0]
    assert vol_stormy > vol_calm * 1.3


def test_walk_forward_folds_are_chronological_and_expanding():
    index = pd.bdate_range("2015-01-01", "2024-12-31")
    folds = walk_forward_splits(index, test_years=[2022, 2023, 2024], val_months=12)

    assert [fold.name for fold in folds] == ["fold_2022", "fold_2023", "fold_2024"]
    for fold in folds:
        assert fold.train.max() < fold.val.min()
        assert fold.val.max() < fold.test.min()
        year = int(fold.name.split("_")[1])
        assert (fold.test.year == year).all()
        # 12-month validation window directly precedes the test year
        assert fold.val.min() >= fold.test.min() - pd.DateOffset(months=13)
    # expanding train
    assert len(folds[1].train) > len(folds[0].train)
    assert len(folds[2].train) > len(folds[1].train)


def test_walk_forward_embargo_trims_tails():
    index = pd.bdate_range("2018-01-01", "2022-12-31")
    plain = walk_forward_splits(index, test_years=[2022], val_months=12)[0]
    embargoed = walk_forward_splits(index, test_years=[2022], val_months=12, embargo_days=5)[0]
    assert len(embargoed.train) == len(plain.train) - 5
    assert len(embargoed.val) == len(plain.val) - 5
    assert embargoed.test.equals(plain.test)


def test_vendored_provider_with_walk_forward(tmp_path):
    vendor_data(
        output_dir=tmp_path, tickers=list(UNIVERSE_10), start="2018-01-01", end="2021-12-31", source="synthetic", seed=5
    )
    config = validate_config(
        {
            "experiment": {"seed": 5},
            "data": {
                "provider": "vendored",
                "vendored_dir": str(tmp_path),
                "start_date": "2018-01-01",
                "end_date": "2021-12-31",
                "tickers": list(UNIVERSE_10),
                "feature_set": "rich",
                "include_aux_features": True,
                "walk_forward": {"test_years": [2021], "val_months": 12},
                "fold_index": 0,
            },
        }
    )
    dataset = prepare_dataset(config)

    assert "SPY_momentum_63d" in dataset.features.columns
    assert "xasset_mean_corr_63d" in dataset.features.columns
    assert "aux_rf_level" in dataset.features.columns
    assert dataset.rf_daily is not None
    assert (dataset.rf_daily >= 0.0).all()
    assert not dataset.features.isna().any().any()

    # walk-forward split: test is exactly calendar-2021
    assert (dataset.splits["test"].year == 2021).all()
    assert dataset.splits["val"].max() < dataset.splits["test"].min()
    assert dataset.splits["train"].max() < dataset.splits["val"].min()

    # normalization fit on train only
    train_features = dataset.features.loc[dataset.splits["train"]]
    assert train_features.mean().abs().max() < 1e-6


def test_synthetic_snapshot_is_seed_deterministic(tmp_path):
    prices_a, aux_a = build_synthetic_snapshot(list(UNIVERSE_10), "2019-01-01", "2020-12-31", seed=9)
    prices_b, aux_b = build_synthetic_snapshot(list(UNIVERSE_10), "2019-01-01", "2020-12-31", seed=9)
    pd.testing.assert_frame_equal(prices_a, prices_b)
    pd.testing.assert_frame_equal(aux_a, aux_b)


def test_calibrated_correlation_is_psd():
    matrix = calibrated_correlation(list(UNIVERSE_10))
    build_correlation_matrix(matrix.tolist(), len(UNIVERSE_10))  # raises if not PSD
    eigenvalues = np.linalg.eigvalsh(matrix)
    assert eigenvalues.min() > 0.0
