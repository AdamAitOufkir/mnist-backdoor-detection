"""Poisoned-sample detectors. None of them receives the ground-truth poison mask."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DetectionResult:
    """Output contract shared by all detectors.

    Attributes:
        method: detector name.
        flagged: boolean mask over the analysed training set (True = suspicious).
        scores: per-sample anomaly score (higher = more suspicious).
        per_class: per-class diagnostic information (cluster sizes, silhouettes, thresholds...).
        params: hyper-parameters actually used.
        status: "ok", or "unavailable" with ``error`` explaining why.
    """
    method: str
    flagged: np.ndarray
    scores: np.ndarray
    per_class: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def suspicious_indices(self) -> np.ndarray:
        return np.flatnonzero(self.flagged)

    def validate(self, n: int) -> None:
        if self.flagged.shape != (n,) or self.flagged.dtype != bool:
            raise ValueError(f"{self.method}: flagged must be a bool array of shape ({n},)")
        if self.scores.shape != (n,):
            raise ValueError(f"{self.method}: scores must have shape ({n},)")
        if not np.all(np.isfinite(self.scores)):
            raise ValueError(f"{self.method}: non-finite anomaly scores")
