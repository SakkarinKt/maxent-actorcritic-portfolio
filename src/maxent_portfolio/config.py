from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml


ConfigDict = Dict[str, Any]


def load_config(path: str | Path) -> ConfigDict:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a mapping")
    return data


def deep_merge(base: ConfigDict, overrides: ConfigDict) -> ConfigDict:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_sweep_configs(base_path: str | Path, ablations_path: str | Path) -> List[ConfigDict]:
    base = load_config(base_path)
    ablations = load_config(ablations_path).get("ablations", [])
    if not isinstance(ablations, Iterable):
        raise ValueError("Ablations config must contain an iterable under 'ablations'")

    configs: List[ConfigDict] = []
    for ablation in ablations:
        if not isinstance(ablation, dict) or "name" not in ablation:
            raise ValueError("Each ablation must be a mapping with a 'name'")
        variant = deep_merge(base, ablation.get("overrides", {}))
        variant.setdefault("experiment", {})
        variant["experiment"]["name"] = ablation["name"]
        configs.append(variant)
    return configs
