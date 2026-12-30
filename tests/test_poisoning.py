"""Poisoning: rate convention, source-class selection, trigger, labels, immutability, ground-truth mask."""

import numpy as np
import pytest

from src.attacks.backdoor import BackdoorAttack
from src.data.poisoning import TriggerSpec, apply_trigger, create_poisoned_dataset, select_poison_indices

TRIG = TriggerSpec(size=3, corner="bottom_right", margin=1, value=1.0)


def test_trigger_slices_and_mask():
    r, c = TRIG.slices()
    assert (r.start, r.stop, c.start, c.stop) == (24, 27, 24, 27)
    assert TRIG.mask().sum() == 9
    tl = TriggerSpec(size=4, corner="top_left", margin=0)
    assert tl.mask()[:4, :4].all() and tl.mask().sum() == 16


def test_apply_trigger_copies_and_sets_pixels(toy_data):
    x, _ = toy_data
    before = x.copy()
    out = apply_trigger(x[:5], TRIG)
    assert np.array_equal(x, before)                       # input untouched
    assert np.all(out[:, 0, 24:27, 24:27] == 1.0)
    mask = TRIG.mask()
    assert np.array_equal(out[:, 0][:, ~mask], x[:5, 0][:, ~mask])   # nothing else changed


def test_apply_trigger_rejects_normalised_input():
    with pytest.raises(ValueError):
        apply_trigger(np.full((1, 1, 28, 28), -0.42, dtype=np.float32), TRIG)


def test_rate_denominator_is_source_class():
    y = np.array([7] * 200 + [3] * 500 + [1] * 300)
    idx, num, den = select_poison_indices(y, 7, 0.05, seed=0)
    assert den == 200 and num == 10 and len(idx) == 10
    assert np.all(y[idx] == 7)                              # only source-class samples
    assert len(np.unique(idx)) == len(idx)


def test_selection_is_deterministic():
    y = np.repeat(np.arange(10), 100)
    a, _, _ = select_poison_indices(y, 7, 0.1, seed=5)
    b, _, _ = select_poison_indices(y, 7, 0.1, seed=5)
    c, _, _ = select_poison_indices(y, 7, 0.1, seed=6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_poisoned_dataset_labels_mask_and_originals(toy_data):
    x, y = toy_data
    x0, y0 = x.copy(), y.copy()
    p = create_poisoned_dataset(x, y, 7, 3, 0.10, TRIG, seed=1)
    assert np.array_equal(x, x0) and np.array_equal(y, y0)          # clean reference untouched
    assert p.poison_mask.sum() == len(p.poison_indices) == 2         # 10% of 20 class-7 samples
    assert np.all(p.y[p.poison_mask] == 3)
    assert np.all(p.y_original[p.poison_mask] == 7)
    assert np.array_equal(p.y[~p.poison_mask], y[~p.poison_mask])
    assert np.array_equal(p.x[~p.poison_mask], x[~p.poison_mask])
    assert np.all(p.x[p.poison_mask][:, 0, 24:27, 24:27] == 1.0)
    assert p.metadata["numerator_poisoned"] == 2 and p.metadata["denominator_source_class_train"] == 20


def test_triggered_test_set_population(toy_data):
    x, y = toy_data
    atk = BackdoorAttack(7, 3, 0.05, TRIG, seed=0)
    x_before = x.copy()
    t = atk.build_triggered_test_set(x, y)
    assert np.array_equal(x, x_before)                      # clean test set untouched
    assert len(t.eligible_indices) == (y == 7).sum() == len(t.x)
    assert np.all(y[t.eligible_indices] == 7)
    assert np.all(t.x[:, 0, 24:27, 24:27] == 1.0)


def test_attack_rejects_same_classes():
    with pytest.raises(ValueError):
        BackdoorAttack(7, 7, 0.05, TRIG, 0)
