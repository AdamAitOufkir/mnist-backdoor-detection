"""Shared pytest fixtures. Tests use tiny synthetic arrays wherever possible; the few tests that need
real MNIST are skipped automatically if the raw files are not available."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.dataset import _raw_present  # noqa: E402

MNIST_AVAILABLE = _raw_present(ROOT / "data")
requires_mnist = pytest.mark.skipif(not MNIST_AVAILABLE, reason="MNIST raw files not present in data/MNIST/raw")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def toy_data(rng):
    """200 random [0,1] images with balanced labels 0..9 (20 per class)."""
    x = rng.random((200, 1, 28, 28), dtype=np.float32) * 0.5
    y = np.repeat(np.arange(10), 20)
    return x, y


@pytest.fixture
def tiny_cfg(tmp_path):
    """Quick-mode config shrunk for unit tests, writing into a temporary directory."""
    return load_config("quick", {
        "experiment": {"output_root": str(tmp_path / "out"), "device": "cpu"},
        "data": {"train_subset": 600, "val_subset": 200},
        "training": {"epochs": 1, "batch_size": 64},
        "poison_rate_study": {"enabled": False},
        "remediation": {"extra_methods": [], "oracle_upper_bound": True},
    })
