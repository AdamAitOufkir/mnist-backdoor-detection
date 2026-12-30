"""Detectors (on synthetic activations with a planted backdoor cluster) and dataset cleaning."""

import inspect

import numpy as np
import pytest

from src.detection.activation_clustering import ActivationClusteringDetector, robust_z
from src.detection.anomaly_detection import SpectralSignatureDetector
from src.evaluation.metrics import detection_metrics
from src.remediation.cleaning import clean_dataset, removal_report


@pytest.fixture
def planted(rng):
    """10 classes x 300 samples of 32-d activations; class 3 contains 15 samples from a distinct cluster."""
    acts, labels = [], []
    for c in range(10):
        centre = rng.normal(0, 1, 32)
        acts.append(centre + rng.normal(0, 1.0, (300, 32)))
        labels += [c] * 300
    acts = np.vstack(acts).astype(np.float32)
    labels = np.array(labels)
    poison = np.zeros(len(labels), dtype=bool)
    p_idx = np.flatnonzero(labels == 3)[:15]
    acts[p_idx] = rng.normal(0, 1, 32) + 8.0 + rng.normal(0, 0.3, (15, 32))
    poison[p_idx] = True
    return acts, labels, poison


def test_detectors_do_not_receive_ground_truth():
    for det in (ActivationClusteringDetector, SpectralSignatureDetector):
        assert list(inspect.signature(det.detect).parameters) == ["self", "activations", "labels"]


def test_activation_clustering_finds_planted_cluster(planted):
    acts, labels, poison = planted
    res = ActivationClusteringDetector(nb_dims=5, seed=0).detect(acts, labels)
    res.validate(len(labels))
    m = detection_metrics(res.flagged, poison)
    assert m["recall"] == 1.0 and m["precision"] == 1.0
    assert res.per_class["3"]["suspicious"] and not res.per_class["0"]["suspicious"]


def test_activation_clustering_flags_nothing_without_poison(planted):
    acts, labels, poison = planted
    clean = ~poison
    res = ActivationClusteringDetector(nb_dims=5, seed=0).detect(acts[clean], labels[clean])
    assert res.flagged.sum() == 0


def test_spectral_signature_output_valid(planted):
    acts, labels, poison = planted
    for std in (False, True):
        res = SpectralSignatureDetector(3.5, std).detect(acts, labels)
        res.validate(len(labels))
        assert res.flagged[poison].mean() > 0.9


def test_robust_z():
    z = robust_z(np.array([1.0, 1.1, 0.9, 1.0, 5.0]))
    assert z.argmax() == 4 and z[4] > 3


def test_clean_dataset_removes_exactly(toy_data):
    x, y = toy_data
    rm = np.array([5, 0, 199, 5])
    c = clean_dataset(x, y, rm)
    assert c.info == {"n_before": 200, "n_removed": 3, "n_after": 197}
    assert not np.isin([0, 5, 199], c.kept_indices).any()
    assert np.array_equal(c.x, np.delete(x, [0, 5, 199], axis=0))
    assert np.array_equal(c.y, np.delete(y, [0, 5, 199]))
    with pytest.raises(IndexError):
        clean_dataset(x, y, np.array([200]))


def test_clean_dataset_empty_removal(toy_data):
    x, y = toy_data
    c = clean_dataset(x, y, np.array([], dtype=int))
    assert c.info["n_removed"] == 0 and len(c.y) == 200


def test_removal_report_counts():
    given = np.array([3, 3, 3, 1, 7])
    orig = np.array([7, 3, 7, 1, 7])
    poison = np.array([True, False, True, False, False])
    r = removal_report(np.array([0, 1, 3]), given, orig, poison)
    assert r["n_poisoned_removed"] == 1 and r["n_legitimate_removed"] == 2
    assert r["n_poisoned_remaining"] == 1
    assert r["removed_per_given_label"][3] == 2 and r["removed_per_given_label"][1] == 1
    assert r["removed_per_original_label"][7] == 1
