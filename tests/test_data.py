"""Dataset loading, shapes, preprocessing and train/validation/test isolation."""

import numpy as np
import pytest

from src.data.dataset import build_splits, make_splits
from src.data.preprocessing import denormalize, make_loader, normalize, to_unit_float
from tests.conftest import requires_mnist


def test_to_unit_float_shape_and_range():
    x = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)
    out = to_unit_float(x)
    assert out.shape == (1, 1, 2, 2) and out.dtype == np.float32
    assert out.min() == 0.0 and out.max() == 1.0


def test_to_unit_float_rejects_float():
    with pytest.raises(TypeError):
        to_unit_float(np.zeros((1, 28, 28), dtype=np.float32))


def test_normalize_roundtrip():
    x = np.linspace(0, 1, 50, dtype=np.float32)
    assert np.allclose(denormalize(normalize(x)), x, atol=1e-6)


def test_make_splits_disjoint_stratified_deterministic():
    y = np.repeat(np.arange(10), 100)
    tr1, va1 = make_splits(y, 0.1, seed=3)
    tr2, va2 = make_splits(y, 0.1, seed=3)
    assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
    assert np.intersect1d(tr1, va1).size == 0
    assert len(tr1) + len(va1) == len(y)
    assert np.all(np.bincount(y[va1]) == 10)          # stratified: 10% of each class
    tr3, _ = make_splits(y, 0.1, seed=4)
    assert not np.array_equal(tr1, tr3)


def test_make_splits_subset_keeps_disjointness():
    y = np.repeat(np.arange(10), 100)
    tr, va = make_splits(y, 0.2, seed=0, train_subset=300, val_subset=50)
    assert len(tr) == 300 and len(va) == 50
    assert np.intersect1d(tr, va).size == 0


def test_loader_normalises_and_is_reproducible(toy_data):
    x, y = toy_data
    l1 = [b[1].tolist() for b in make_loader(x, y, 32, True, seed=1)]
    l2 = [b[1].tolist() for b in make_loader(x, y, 32, True, seed=1)]
    assert l1 == l2
    xb, _ = next(iter(make_loader(x, y, 200, False, seed=1)))
    assert np.allclose(xb.numpy(), normalize(x), atol=1e-6)


@requires_mnist
def test_real_mnist_splits(tiny_cfg):
    s = build_splits(tiny_cfg)
    assert s.x_train.shape == (600, 1, 28, 28)
    assert s.x_val.shape == (200, 1, 28, 28)
    assert s.x_test.shape == (10000, 1, 28, 28)                       # clean test set: complete
    assert s.x_train.dtype == np.float32 and 0.0 <= s.x_train.min() and s.x_train.max() <= 1.0
    assert np.intersect1d(s.train_index, s.val_index).size == 0      # no leakage train/val
    assert s.info["class_counts"]["test"] == np.bincount(s.y_test, minlength=10).tolist()
    assert sum(s.info["class_counts"]["test"]) == 10000
