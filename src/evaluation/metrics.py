"""Metric definitions (all division-by-zero safe).

* accuracy           = #correct / #samples
* ASR                = #(triggered source-class test images predicted as target) / #(source-class test images)
* detection metrics  : positive class = "poisoned"; prediction = "flagged as suspicious"
      precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils import safe_div


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch {y_true.shape} vs {y_pred.shape}")
    return safe_div(int((y_true == y_pred).sum()), len(y_true))


def attack_success_rate(triggered_preds: np.ndarray, target_class: int) -> float:
    """ASR over the eligible population. ``triggered_preds`` must contain one prediction per eligible
    (source-class) test image; the denominator is therefore ``len(triggered_preds)``."""
    triggered_preds = np.asarray(triggered_preds)
    return safe_div(int((triggered_preds == target_class).sum()), triggered_preds.size)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Confusion matrix C where C[i, j] = #samples of true class i predicted as class j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


def detection_metrics(flagged: np.ndarray, truly_poisoned: np.ndarray) -> dict[str, Any]:
    """Binary detection quality. Both arguments are boolean masks over the training set.

    ``truly_poisoned`` is ground truth and is used here ONLY to score a detector after the fact.
    """
    flagged = np.asarray(flagged, dtype=bool)
    truly_poisoned = np.asarray(truly_poisoned, dtype=bool)
    if flagged.shape != truly_poisoned.shape:
        raise ValueError(f"Mask shape mismatch {flagged.shape} vs {truly_poisoned.shape}")
    tp = int((flagged & truly_poisoned).sum())
    fp = int((flagged & ~truly_poisoned).sum())
    fn = int((~flagged & truly_poisoned).sum())
    tn = int((~flagged & ~truly_poisoned).sum())
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": safe_div(fp, fp + tn), "n_flagged": int(flagged.sum()),
            "n_poisoned": int(truly_poisoned.sum()), "n_total": int(flagged.size),
            "confusion_matrix": [[tn, fp], [fn, tp]]}
