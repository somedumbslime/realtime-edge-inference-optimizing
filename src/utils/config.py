from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_paths(config: dict[str, Any], root: Path) -> dict[str, Any]:
    paths = config.get("paths", {})
    for key, value in paths.items():
        if not isinstance(value, str):
            continue
        p = Path(value)
        if not p.is_absolute():
            paths[key] = str((root / p).resolve())
    config["paths"] = paths
    return config


def load_config(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    project_root = config_path.parent.parent

    default_config_path = project_root / "configs" / "default.yaml"
    if not default_config_path.exists():
        raise FileNotFoundError(f"Default config not found: {default_config_path}")

    with default_config_path.open("r", encoding="utf-8") as f:
        default_cfg = yaml.safe_load(f) or {}

    with config_path.open("r", encoding="utf-8") as f:
        override_cfg = yaml.safe_load(f) or {}

    merged = _deep_merge(default_cfg, override_cfg)
    merged["project_root"] = str(project_root.resolve())
    return _resolve_paths(merged, project_root)


def apply_runtime_overrides(config: dict[str, Any], imgsz: int | None = None) -> dict[str, Any]:
    cfg = deepcopy(config)
    if imgsz is not None:
        cfg["inference"]["imgsz"] = int(imgsz)
    return cfg

