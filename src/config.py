"""Configuration loading.

All YAML files in ``configs/`` are deep-merged into a single nested dictionary, then the
per-mode overrides of ``configs/experiment.yaml`` (``modes.quick`` / ``modes.full``) are applied,
and finally CLI overrides. Paths are resolved relative to the project root with pathlib.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_DIR: Path = PROJECT_ROOT / "configs"
CONFIG_FILES = ("baseline.yaml", "attack.yaml", "detection.yaml", "remediation.yaml", "experiment.yaml")
VALID_MODES = ("quick", "full")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path: Path) -> dict[str, Any]:
    """Load one YAML file, failing loudly with the file name if it is missing or malformed."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file missing: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a mapping at top level.")
    return data


def validate_config(cfg: dict[str, Any]) -> None:
    """Sanity checks that catch misconfiguration before any expensive work starts."""
    atk = cfg["attack"]
    if atk["source_class"] == atk["target_class"]:
        raise ValueError("attack.source_class and attack.target_class must differ.")
    for cls in (atk["source_class"], atk["target_class"]):
        if not 0 <= int(cls) < cfg["model"]["num_classes"]:
            raise ValueError(f"Class {cls} outside [0, {cfg['model']['num_classes']}).")
    if not 0.0 < float(atk["poison_rate"]) <= 1.0:
        raise ValueError("attack.poison_rate must be in (0, 1].")
    trig = atk["trigger"]
    if trig["corner"] not in {"top_left", "top_right", "bottom_left", "bottom_right"}:
        raise ValueError(f"Unknown trigger corner {trig['corner']}.")
    if int(trig["size"]) + int(trig["margin"]) > 28:
        raise ValueError("Trigger does not fit in a 28x28 image.")
    if int(cfg["training"]["epochs"]) < 1:
        raise ValueError("training.epochs must be >= 1.")
    if not 0.0 < float(cfg["data"]["val_fraction"]) < 1.0:
        raise ValueError("data.val_fraction must be in (0, 1).")


def load_config(mode: str = "quick", overrides: dict[str, Any] | None = None,
                config_dir: Path | None = None) -> dict[str, Any]:
    """Build the effective configuration for ``mode`` (``quick`` or ``full``).

    Args:
        mode: experiment mode; selects ``modes.<mode>`` overrides from experiment.yaml.
        overrides: nested dict of extra overrides (e.g. from CLI flags), applied last.
        config_dir: alternative configs directory (used by tests).
    Returns:
        A nested dict with keys data, model, training, attack, poison_rate_study, detection,
        remediation, experiment, mode, paths.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got '{mode}'.")
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR
    merged: dict[str, Any] = {}
    for name in CONFIG_FILES:
        merged = deep_merge(merged, load_yaml(config_dir / name))
    mode_overrides = merged.pop("modes", {}).get(mode, {})
    merged = deep_merge(merged, mode_overrides)
    merged = deep_merge(merged, overrides or {})
    merged["mode"] = mode
    validate_config(merged)

    out_root = Path(merged["experiment"]["output_root"])
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    run_dir = out_root / mode
    data_root = Path(merged["experiment"]["data_root"])
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    merged["paths"] = {
        "project_root": PROJECT_ROOT,
        "data_root": data_root,
        "output_root": out_root,
        "run_dir": run_dir,
        "models": run_dir / "models",
        "figures": run_dir / "figures",
        "metrics": run_dir / "metrics",
        "logs": run_dir / "logs",
    }
    return merged


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create every output directory referenced in ``cfg['paths']``."""
    for key, path in cfg["paths"].items():
        if key in {"project_root", "data_root"}:
            continue
        Path(path).mkdir(parents=True, exist_ok=True)


def serializable_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy of the config with paths turned into project-relative strings (for saving/hashing)."""
    out = copy.deepcopy(cfg)
    paths = out.pop("paths", {})
    out["paths"] = {}
    for k, v in paths.items():
        try:
            out["paths"][k] = Path(v).resolve().relative_to(PROJECT_ROOT).as_posix() or "."
        except ValueError:
            out["paths"][k] = Path(v).as_posix()
    return out
