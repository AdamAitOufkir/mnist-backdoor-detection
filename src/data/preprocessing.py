"""Pixel preprocessing.

Pipeline convention used everywhere in the project:

    uint8 [0, 255]  --to_unit_float-->  float32 [0, 1]  --(trigger here)-->  --normalize-->  model input

The trigger is always written on the [0, 1] scale BEFORE normalisation, so a white trigger pixel
(1.0) becomes (1.0 - mean) / std = 2.8215 for the network, identically at training and test time.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

MNIST_MEAN: float = 0.1307
MNIST_STD: float = 0.3081


def to_unit_float(images_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 images (N, 28, 28) to float32 in [0, 1] with an explicit channel axis (N, 1, 28, 28)."""
    if images_uint8.dtype != np.uint8:
        raise TypeError(f"Expected uint8 images, got {images_uint8.dtype}.")
    x = images_uint8.astype(np.float32) / 255.0
    if x.ndim == 3:
        x = x[:, None, :, :]
    return x


def normalize(x01: np.ndarray | torch.Tensor, mean: float = MNIST_MEAN, std: float = MNIST_STD):
    """Standardise [0, 1] pixels: (x - mean) / std. Works for NumPy arrays and tensors."""
    return (x01 - mean) / std


def denormalize(x: np.ndarray | torch.Tensor, mean: float = MNIST_MEAN, std: float = MNIST_STD):
    """Inverse of :func:`normalize` (used only for display)."""
    return x * std + mean


def make_loader(x01: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int,
                mean: float = MNIST_MEAN, std: float = MNIST_STD) -> DataLoader:
    """Build a DataLoader from [0, 1] images. Normalisation is applied once here, after any trigger.

    A dedicated, seeded ``torch.Generator`` makes the shuffling order reproducible.
    ``num_workers=0`` keeps everything in-process (simplest + deterministic on every OS).
    """
    if len(x01) != len(y):
        raise ValueError(f"x and y length mismatch: {len(x01)} vs {len(y)}")
    xt = torch.from_numpy(normalize(np.asarray(x01, dtype=np.float32), mean, std))
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=shuffle,
                      generator=gen, num_workers=0, drop_last=False)
