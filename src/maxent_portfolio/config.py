from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .schema import validate_config

ConfigDict = dict[str, Any]


def load_config(path: str | Path) -> ConfigDict:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a mapping")
    return validate_config(data)


def deep_merge(base: ConfigDict, overrides: ConfigDict) -> ConfigDict:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_raw_config(path: str | Path) -> ConfigDict:
    """Load YAML without schema validation (for override fragments)."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a mapping")
    return data


def load_sweep_configs(base_path: str | Path, ablations_path: str | Path) -> list[ConfigDict]:
    base = load_raw_config(base_path)
    ablations = load_raw_config(ablations_path).get("ablations", [])
    if not isinstance(ablations, Iterable):
        raise ValueError("Ablations config must contain an iterable under 'ablations'")

    configs: list[ConfigDict] = []
    for ablation in ablations:
        if not isinstance(ablation, dict) or "name" not in ablation:
            raise ValueError("Each ablation must be a mapping with a 'name'")
        variant = deep_merge(base, ablation.get("overrides", {}))
        variant.setdefault("experiment", {})
        variant["experiment"]["name"] = ablation["name"]
        configs.append(validate_config(variant))
    return configs
