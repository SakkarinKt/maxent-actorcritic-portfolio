import pytest

from maxent_portfolio.config import deep_merge
from maxent_portfolio.schema import validate_config


def test_deep_merge_overrides_nested_mappings():
    base = {"agent": {"alpha": 0.2, "hidden_dim": 128}, "environment": {"window_size": 20}}
    overrides = {"agent": {"alpha": 0.0}, "environment": {"transaction_cost": 0.001}}

    merged = deep_merge(base, overrides)

    assert merged["agent"]["alpha"] == 0.0
    assert merged["agent"]["hidden_dim"] == 128
    assert merged["environment"]["window_size"] == 20
    assert merged["environment"]["transaction_cost"] == 0.001


def test_validate_config_fills_defaults():
    config = validate_config({})
    assert config["agent"]["policy_type"] == "gaussian_softmax"
    assert config["environment"]["window_size"] == 20
    assert config["training"]["selection_metric"] == "sharpe"


def test_validate_config_rejects_typo_keys():
    with pytest.raises(ValueError):
        validate_config({"agent": {"hidden_dmi": 64}})
    with pytest.raises(ValueError):
        validate_config({"environments": {}})


def test_validate_config_rejects_zero_alpha_with_tuning():
    with pytest.raises(ValueError):
        validate_config({"agent": {"entropy_tuning": True, "alpha": 0.0}})
    # but exact zero is allowed when tuning is off (true entropy-off ablation)
    config = validate_config({"agent": {"entropy_tuning": False, "alpha": 0.0}})
    assert config["agent"]["alpha"] == 0.0


def test_validate_config_requires_test_split_headroom():
    with pytest.raises(ValueError):
        validate_config({"data": {"train_ratio": 0.9, "val_ratio": 0.2}})
