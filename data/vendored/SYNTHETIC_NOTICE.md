# Synthetic data notice

This snapshot was GENERATED (correlated, regime-switching GBM calibrated to 2010-2024 ETF behavior), because the build environment had no market-data egress. It is deterministic given the seed in METADATA.json.

To replace it with real market data, run `fetch-data` in an environment with network access and commit the refreshed files. Nothing else changes — the training/evaluation pipeline is identical for real and synthetic snapshots.
