from maxent_portfolio.config import deep_merge


def test_deep_merge_overrides_nested_mappings():
    base = {"agent": {"alpha": 0.2, "hidden_dim": 128}, "environment": {"window_size": 20}}
    overrides = {"agent": {"alpha": 0.0}, "environment": {"transaction_cost": 0.001}}

    merged = deep_merge(base, overrides)

    assert merged["agent"]["alpha"] == 0.0
    assert merged["agent"]["hidden_dim"] == 128
    assert merged["environment"]["window_size"] == 20
    assert merged["environment"]["transaction_cost"] == 0.001
