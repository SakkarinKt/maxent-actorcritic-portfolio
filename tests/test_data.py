import pandas as pd

from maxent_portfolio.data import engineer_features, split_index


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
