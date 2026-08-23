"""Daily allocation inference: checkpoint -> today's target weights (the product surface).

Loads a v2 checkpoint (which embeds the resolved training config, the feature
normalization statistics, and the ticker universe), pulls the latest prices via
the configured data provider, rebuilds features exactly as in training, and
runs the deterministic policy once. The emitted weights are the target
allocation for the trading session AFTER ``as_of`` (observation windows end the
day before the reward day, matching the training convention).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import apply_normalization, generate_synthetic_prices, load_csv_prices, load_vendored_data
from .features import engineer_features
from .log import get_logger
from .sac import SACAgent

logger = get_logger(__name__)


def _load_prices(config: dict) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    data_cfg = config["data"]
    provider = data_cfg["provider"]
    if provider == "vendored":
        return load_vendored_data(data_cfg)
    if provider == "csv":
        return load_csv_prices(data_cfg), None
    if provider == "yahoo":
        from .data import _extract_close_prices, download_yahoo_data

        raw = download_yahoo_data(
            tickers=data_cfg["tickers"],
            start_date=data_cfg["start_date"],
            end_date=data_cfg["end_date"],
            cache_dir=data_cfg["cache_dir"],
        )
        return _extract_close_prices(raw), None
    if provider == "synthetic":
        synthetic_cfg = data_cfg.get("synthetic") or {}
        prices = generate_synthetic_prices(
            tickers=data_cfg["tickers"],
            start_date=data_cfg["start_date"],
            periods=synthetic_cfg.get("periods", 1500),
            annual_drift=synthetic_cfg.get("annual_drift"),
            annual_volatility=synthetic_cfg.get("annual_volatility"),
            start_price=float(synthetic_cfg.get("start_price", 100.0)),
            seed=int(config["experiment"]["seed"]),
            correlation=synthetic_cfg.get("correlation"),
            regimes=synthetic_cfg.get("regimes"),
        )
        return prices, None
    raise ValueError(f"Unsupported data provider: {provider}")


def generate_allocation(
    checkpoint_path: str | Path,
    as_of: str | None = None,
    holdings: dict[str, float] | None = None,
    stale_after_days: int = 7,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    payload = SACAgent.load_payload(checkpoint_path)
    metadata = payload.get("metadata") or {}
    config = metadata.get("config")
    normalization = metadata.get("normalization")
    tickers = metadata.get("tickers")
    if not config or not tickers:
        raise ValueError(
            "Checkpoint lacks embedded config/tickers metadata; retrain with the current pipeline "
            "(only best_validation/episode checkpoints written by train_experiment are supported)."
        )

    prices, aux = _load_prices(config)
    data_cfg = config["data"]
    features, _ = engineer_features(
        prices,
        feature_set=data_cfg.get("feature_set", "basic"),
        aux=aux if data_cfg.get("include_aux_features", False) else None,
    )
    if normalization:
        features = apply_normalization(features, normalization)

    as_of_ts = pd.Timestamp(as_of) if as_of else features.index[-1]
    valid_index = features.index[features.index <= as_of_ts]
    if len(valid_index) == 0:
        raise ValueError(f"No feature rows available on or before {as_of_ts.date()}")
    as_of_ts = valid_index[-1]
    position = features.index.get_loc(as_of_ts)

    window_size = config["environment"]["window_size"]
    if position + 1 < window_size:
        raise ValueError(f"Need {window_size} feature rows before {as_of_ts.date()}; only {position + 1} available")
    window = features.iloc[position + 1 - window_size : position + 1].to_numpy(dtype=np.float32)

    weight_vector = np.zeros(len(tickers) + 1, dtype=np.float32)
    if holdings:
        for i, ticker in enumerate(tickers):
            weight_vector[i] = float(holdings.get(ticker, 0.0))
        weight_vector[-1] = float(holdings.get("CASH", max(0.0, 1.0 - weight_vector[:-1].sum())))
        total = weight_vector.sum()
        if total <= 0:
            raise ValueError("Holdings must sum to a positive value")
        weight_vector /= total
    else:
        weight_vector[-1] = 1.0  # fresh portfolio: all cash

    observation = np.concatenate([window.reshape(-1), weight_vector])
    expected_dim = payload["sac_config"]["state_dim"]
    if observation.shape[0] != expected_dim:
        raise ValueError(
            f"Observation dim {observation.shape[0]} does not match checkpoint state_dim {expected_dim}; "
            "the data config (tickers/features/window) must match training."
        )

    agent = SACAgent.from_checkpoint(checkpoint_path)
    action = agent.act(observation, deterministic=True)

    warnings: list[str] = []
    age_days = (datetime.now(UTC).date() - as_of_ts.date()).days
    if age_days > stale_after_days:
        warnings.append(f"Latest data is {age_days} days old (as_of {as_of_ts.date()}); refresh the data snapshot.")
    metadata_path = Path(data_cfg.get("vendored_dir", "data/vendored")) / "METADATA.json"
    if data_cfg.get("provider") == "vendored" and metadata_path.exists():
        vendor_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if vendor_metadata.get("synthetic"):
            warnings.append("Data snapshot is SYNTHETIC — this allocation is a pipeline demo, not investment advice.")

    return {
        "as_of": str(as_of_ts.date()),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "weights": {name: round(float(value), 6) for name, value in zip([*tickers, "CASH"], action, strict=True)},
        "universe": list(tickers),
        "policy_type": payload["sac_config"]["policy_type"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "warnings": warnings,
    }


def format_allocation(allocation: dict) -> str:
    lines = [
        f"Target allocation for the session after {allocation['as_of']} "
        f"(policy: {allocation['policy_type']}, generated {allocation['generated_at']}):",
        "",
    ]
    for name, weight in sorted(allocation["weights"].items(), key=lambda item: -item[1]):
        bar = "#" * int(round(weight * 40))
        lines.append(f"  {name:>6}  {weight * 100:6.2f}%  {bar}")
    for warning in allocation["warnings"]:
        lines.append(f"\nWARNING: {warning}")
    return "\n".join(lines)
