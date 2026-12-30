"""Remove (quarantine) detector-flagged samples from the poisoned training set.

The cleaning step takes ONLY the detector's suspicious indices. Ground truth is passed separately to
:func:`removal_report` purely to describe, after the fact, what was actually removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CleanedDataset:
    x: np.ndarray
    y: np.ndarray
    kept_indices: np.ndarray      # positions in the poisoned training set that were kept
    removed_indices: np.ndarray   # positions that were quarantined
    info: dict[str, Any] = field(default_factory=dict)


def clean_dataset(x: np.ndarray, y: np.ndarray, suspicious_indices: np.ndarray) -> CleanedDataset:
    """Return a new dataset without the suspicious samples (inputs are not modified)."""
    n = len(y)
    suspicious_indices = np.unique(np.asarray(suspicious_indices, dtype=np.int64))
    if suspicious_indices.size and (suspicious_indices.min() < 0 or suspicious_indices.max() >= n):
        raise IndexError("Suspicious index out of range of the training set.")
    keep = np.ones(n, dtype=bool)
    keep[suspicious_indices] = False
    kept = np.flatnonzero(keep)
    return CleanedDataset(x=x[kept].copy(), y=y[kept].copy(), kept_indices=kept, removed_indices=suspicious_indices,
                          info={"n_before": int(n), "n_removed": int(suspicious_indices.size), "n_after": int(kept.size)})


def removal_report(removed_indices: np.ndarray, given_labels: np.ndarray, original_labels: np.ndarray,
                   poison_mask: np.ndarray, num_classes: int = 10) -> dict[str, Any]:
    """Post-hoc description of a removal (uses ground truth ONLY for reporting).

    * removed per given label (what the defender sees)
    * removed per original label (true digit identity)
    * how many removed samples were really poisoned vs legitimate
    """
    removed_indices = np.asarray(removed_indices, dtype=np.int64)
    rem_given = given_labels[removed_indices]
    rem_orig = original_labels[removed_indices]
    rem_poison = poison_mask[removed_indices]
    legit_removed_per_class = np.bincount(rem_given[~rem_poison], minlength=num_classes)
    legit_total_per_class = np.bincount(given_labels[~poison_mask], minlength=num_classes)
    return {
        "n_removed": int(removed_indices.size),
        "removed_per_given_label": np.bincount(rem_given, minlength=num_classes).tolist(),
        "removed_per_original_label": np.bincount(rem_orig, minlength=num_classes).tolist(),
        "n_poisoned_removed": int(rem_poison.sum()),
        "n_legitimate_removed": int((~rem_poison).sum()),
        "n_poisoned_remaining": int(poison_mask.sum() - rem_poison.sum()),
        "fraction_of_poison_removed": float(rem_poison.sum() / max(poison_mask.sum(), 1)),
        "legitimate_removed_per_class": legit_removed_per_class.tolist(),
        "fraction_of_legitimate_data_removed": float((~rem_poison).sum() / max((~poison_mask).sum(), 1)),
        "fraction_legit_removed_per_class": (legit_removed_per_class / np.maximum(legit_total_per_class, 1)).tolist(),
    }
