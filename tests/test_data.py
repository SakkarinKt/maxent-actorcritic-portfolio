import pandas as pd

from maxent_portfolio.data import (
    apply_normalization,
    engineer_features,
    load_csv_prices,
    normalize_features,
    split_index,
)


def test_engineer_features_produces_expected_columns(sample_prices: pd.DataFrame):
    features, returns = engineer_features(sample_prices)

    assert not features.empty
    assert not returns.empty
    assert "SPY_return_1d" in features.columns
    assert "QQQ_momentum_20d" in features.columns


def test_split_index_is_deterministic(sample_prices: pd.DataFrame):
    features, _ = engineer_features(sample_prices)

    split_a = split_index(features.index, 0.6, 0.2)
    split_b = split_index(features.index, 0.6, 0.2)

    assert split_a["train"].equals(split_b["train"])
    assert split_a["val"].equals(split_b["val"])
    assert split_a["test"].equals(split_b["test"])


def test_normalize_features_uses_train_statistics(sample_prices: pd.DataFrame):
    features, _ = engineer_features(sample_prices)
    splits = split_index(features.index, 0.6, 0.2)

    normalized, stats = normalize_features(features, splits["train"])

    assert normalized.loc[splits["train"]].mean().abs().max() < 1e-6
    assert set(stats) == {"mean", "std"}
    assert set(stats["mean"]) == set(features.columns)


def test_apply_normalization_matches_fit(sample_prices: pd.DataFrame):
    features, _ = engineer_features(sample_prices)
    splits = split_index(features.index, 0.6, 0.2)
    normalized, stats = normalize_features(features, splits["train"])

    reapplied = apply_normalization(features, stats)
    pd.testing.assert_frame_equal(normalized, reapplied)


def test_load_csv_prices_from_wide_file(tmp_path, sample_prices: pd.DataFrame):
    csv_path = tmp_path / "prices.csv"
    sample_prices.reset_index(names="Date").to_csv(csv_path, index=False)

    prices = load_csv_prices(
        {
            "tickers": ["SPY", "QQQ", "TLT"],
            "start_date": "2020-01-10",
            "end_date": "2020-02-10",
            "csv": {"path": str(csv_path), "date_column": "Date"},
        }
    )

    assert list(prices.columns) == ["SPY", "QQQ", "TLT"]
    assert prices.index.min() >= pd.Timestamp("2020-01-10")
    assert prices.index.max() <= pd.Timestamp("2020-02-10")
