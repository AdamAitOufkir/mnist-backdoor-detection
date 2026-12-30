"""MNIST loading and reproducible train / validation / test partitioning.

* The official 60,000-image training file is split (stratified, seeded) into train and validation.
* The official 10,000-image test file is the clean test set: it is never modified, subsampled or
  poisoned. Triggered test images are always built as a *separate copy* (see attacks/backdoor.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from src.data.preprocessing import to_unit_float

RAW_FILES = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")


@dataclass
class DataSplits:
    """Container for the three partitions, all as float32 [0,1] arrays of shape (N, 1, 28, 28).

    ``train_index`` / ``val_index`` are indices into the official 60k training file so every
    sample can be traced back to its origin. Test indices are the identity (0..9999).
    """
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_index: np.ndarray
    val_index: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)


def _raw_present(data_root: Path) -> bool:
    raw = Path(data_root) / "MNIST" / "raw"
    return all((raw / f).exists() or (raw / f"{f}.gz").exists() for f in RAW_FILES)


def load_mnist_arrays(data_root: Path, allow_download: bool = True) -> tuple[np.ndarray, ...]:
    """Return (x_train_uint8, y_train, x_test_uint8, y_test) for the official MNIST files.

    Uses torchvision's MNIST reader. If the raw files are absent and ``allow_download`` is True,
    torchvision downloads them into ``data_root/MNIST/raw``.
    """
    from torchvision.datasets import MNIST  # imported lazily: heavy import

    data_root = Path(data_root)
    present = _raw_present(data_root)
    if not present and not allow_download:
        raise FileNotFoundError(
            f"MNIST raw files not found under {data_root / 'MNIST' / 'raw'} and downloading is disabled.")
    try:
        train = MNIST(root=str(data_root), train=True, download=not present)
        test = MNIST(root=str(data_root), train=False, download=not present)
    except RuntimeError as exc:  # torchvision raises RuntimeError when files are missing/corrupt
        raise RuntimeError(
            f"Could not load MNIST from {data_root}. Check your internet connection or copy the four "
            f"raw MNIST files into {data_root / 'MNIST' / 'raw'}. Original error: {exc}") from exc
    x_tr = train.data.numpy().astype(np.uint8)
    y_tr = train.targets.numpy().astype(np.int64)
    x_te = test.data.numpy().astype(np.uint8)
    y_te = test.targets.numpy().astype(np.int64)
    return x_tr, y_tr, x_te, y_te


def stratified_subset(indices: np.ndarray, labels: np.ndarray, size: int | None, seed: int) -> np.ndarray:
    """Return a stratified, seeded subset of ``indices`` of the given size (or all if size is None)."""
    if size is None or size >= len(indices):
        return np.sort(indices)
    subset, _ = train_test_split(indices, train_size=int(size), stratify=labels, random_state=seed)
    return np.sort(subset)


def make_splits(y_full_train: np.ndarray, val_fraction: float, seed: int,
                train_subset: int | None = None, val_subset: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Stratified, seeded split of the official training indices into train and validation.

    Optional subsetting (quick mode) is applied *after* the split, so train and validation remain
    disjoint by construction.
    """
    all_idx = np.arange(len(y_full_train))
    tr_idx, va_idx = train_test_split(all_idx, test_size=val_fraction, stratify=y_full_train,
                                      random_state=seed)
    tr_idx = stratified_subset(tr_idx, y_full_train[tr_idx], train_subset, seed)
    va_idx = stratified_subset(va_idx, y_full_train[va_idx], val_subset, seed)
    if np.intersect1d(tr_idx, va_idx).size:
        raise AssertionError("Train/validation overlap detected - this must never happen.")
    return np.sort(tr_idx), np.sort(va_idx)


def class_counts(y: np.ndarray, num_classes: int = 10) -> list[int]:
    return np.bincount(np.asarray(y, dtype=np.int64), minlength=num_classes).astype(int).tolist()


def build_splits(cfg: dict[str, Any]) -> DataSplits:
    """Load MNIST and build the three partitions described in the configuration."""
    seed = int(cfg["experiment"]["seed"])
    dcfg = cfg["data"]
    x_tr_u8, y_tr, x_te_u8, y_te = load_mnist_arrays(cfg["paths"]["data_root"],
                                                     bool(cfg["experiment"].get("allow_download", True)))
    tr_idx, va_idx = make_splits(y_tr, float(dcfg["val_fraction"]), seed,
                                 dcfg.get("train_subset"), dcfg.get("val_subset"))
    x_all = to_unit_float(x_tr_u8)
    splits = DataSplits(
        x_train=x_all[tr_idx], y_train=y_tr[tr_idx].copy(),
        x_val=x_all[va_idx], y_val=y_tr[va_idx].copy(),
        x_test=to_unit_float(x_te_u8), y_test=y_te.copy(),
        train_index=tr_idx, val_index=va_idx,
    )
    splits.info = {
        "dataset": "MNIST",
        "image_shape": list(splits.x_train.shape[1:]),
        "num_classes": int(cfg["model"]["num_classes"]),
        "pixel_range_before_normalization": [float(splits.x_train.min()), float(splits.x_train.max())],
        "normalization": dcfg["normalization"],
        "official_train_size": int(len(y_tr)),
        "official_test_size": int(len(y_te)),
        "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_test": int(len(y_te)),
        "val_fraction": float(dcfg["val_fraction"]),
        "train_subset": dcfg.get("train_subset"), "val_subset": dcfg.get("val_subset"),
        "split_seed": seed,
        "class_counts": {"train": class_counts(splits.y_train), "val": class_counts(splits.y_val),
                         "test": class_counts(splits.y_test)},
    }
    return splits
