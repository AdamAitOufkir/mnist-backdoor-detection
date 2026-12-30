"""Metric correctness and division-by-zero safety."""

import numpy as np
import pytest

from src.evaluation.metrics import accuracy, attack_success_rate, confusion, detection_metrics


def test_accuracy():
    assert accuracy(np.array([1, 2, 3, 4]), np.array([1, 2, 0, 4])) == 0.75
    assert accuracy(np.array([]), np.array([])) == 0.0
    with pytest.raises(ValueError):
        accuracy(np.array([1]), np.array([1, 2]))


def test_asr_denominator_is_eligible_population():
    preds = np.array([3, 3, 7, 1, 3])                         # 5 triggered source images
    assert attack_success_rate(preds, 3) == pytest.approx(3 / 5)
    assert attack_success_rate(np.array([], dtype=int), 3) == 0.0


def test_detection_metrics_known_values():
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    flag = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
    m = detection_metrics(flag, truth)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 5)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    assert m["confusion_matrix"] == [[5, 1], [1, 3]]


def test_detection_metrics_zero_division():
    truth = np.array([0, 0, 1], dtype=bool)
    m = detection_metrics(np.zeros(3, dtype=bool), truth)      # nothing flagged
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
    m = detection_metrics(np.zeros(3, dtype=bool), np.zeros(3, dtype=bool))
    assert m["recall"] == 0.0 and m["false_positive_rate"] == 0.0


def test_confusion():
    cm = confusion(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
