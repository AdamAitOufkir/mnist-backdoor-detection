"""Cross-cutting helpers: seeding, device selection, JSON I/O, logging, hashing, environment capture."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch RNGs and (optionally) force deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """Return a torch device. ``auto`` picks CUDA when available, otherwise CPU."""
    requested = (requested or "auto").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested (--device cuda) but torch.cuda.is_available() is False. "
            "Use --device cpu or --device auto."
        )
    if requested not in {"cpu"} and not requested.startswith("cuda"):
        raise ValueError(f"Unknown device '{requested}'. Expected auto, cpu or cuda[:N].")
    return torch.device(requested)


def _to_serializable(obj: Any) -> Any:
    """Convert NumPy / torch / pathlib / dataclass objects into JSON-friendly types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_serializable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def save_json(data: Any, path: Path) -> Path:
    """Write ``data`` as pretty JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_to_serializable(data), fh, indent=2, ensure_ascii=False)
    return path


def load_json(path: Path) -> Any:
    """Read a JSON file; raises FileNotFoundError with a helpful message."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expected JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def stable_hash(obj: Any, length: int = 16) -> str:
    """Deterministic short SHA-256 hash of any JSON-serialisable object (used for cache keys)."""
    payload = json.dumps(_to_serializable(obj), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def array_hash(arr: np.ndarray, length: int = 16) -> str:
    """Hash the raw bytes of an array (used to fingerprint datasets and index sets)."""
    arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode())
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()[:length]


def get_logger(name: str, log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Console + optional file logger. Re-calling with a new file adds a file handler once."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        existing = {Path(h.baseFilename) for h in logger.handlers if isinstance(h, logging.FileHandler)}
        if log_file.resolve() not in existing:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def environment_info(device: torch.device | None = None) -> dict[str, Any]:
    """Capture interpreter, OS, hardware and library versions for reproducibility."""
    packages = ["torch", "torchvision", "numpy", "scikit-learn", "scipy", "pandas", "matplotlib",
                "seaborn", "adversarial-robustness-toolbox", "PyYAML"]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_used": str(device) if device is not None else None,
        "packages": {p: _pkg_version(p) for p in packages},
    }


def safe_div(num: float, den: float) -> float:
    """Division that returns 0.0 instead of raising when the denominator is 0."""
    return float(num) / float(den) if den else 0.0
