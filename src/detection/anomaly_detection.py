"""Complementary detector: Spectral Signatures (Tran, Li & Madry, 2018) with a robust threshold.

For every class c (given label):
    1. centre the activations: M = A_c - mean(A_c)
    2. v = top right-singular vector of M (direction of largest variance)
    3. score_i = |<M_i, v>|  (how far sample i lies along that direction)
Poisoned samples, being a coherent sub-population, dominate the top singular direction of the
hijacked class, so they get large scores. A sample is flagged when its score is an outlier inside
its own class: robust_z(score_i) > z_threshold (median/MAD). Unlike the original paper we do NOT
assume a known poisoning budget (``1.5 * eps`` removal), which would need knowledge of the attack.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.detection import DetectionResult
from src.detection.activation_clustering import robust_z


class SpectralSignatureDetector:
    """``standardize=False`` is the original formulation (centred raw activations).
    ``standardize=True`` additionally divides each unit by its within-class std (same preprocessing as
    our activation-clustering detector), so low-variance but highly specific units are not drowned out by
    high-variance "handwriting style" units."""

    def __init__(self, z_threshold: float = 3.5, standardize: bool = False,
                 name: str = "spectral_signature") -> None:
        self.name = name
        self.params = {"z_threshold": float(z_threshold), "standardize": bool(standardize)}

    @classmethod
    def from_config(cls, det_cfg: dict[str, Any], key: str = "spectral_signature") -> "SpectralSignatureDetector":
        c = det_cfg[key]
        return cls(float(c["z_threshold"]), bool(c.get("standardize", False)), name=key)

    def detect(self, activations: np.ndarray, labels: np.ndarray) -> DetectionResult:
        n = len(labels)
        flagged = np.zeros(n, dtype=bool)
        scores = np.zeros(n, dtype=float)
        per_class: dict[str, Any] = {}
        for c in np.unique(labels):
            pos = np.flatnonzero(labels == c)
            if len(pos) < 3:
                continue
            m = activations[pos].astype(np.float64)
            m = m - m.mean(0, keepdims=True)
            if self.params["standardize"]:
                sd = m.std(0, keepdims=True)
                m = m / np.where(sd > 1e-8, sd, 1.0)
            _, svals, vt = np.linalg.svd(m, full_matrices=False)
            proj = np.abs(m @ vt[0])
            z = robust_z(proj)
            scores[pos] = z
            fl = z > self.params["z_threshold"]
            flagged[pos[fl]] = True
            per_class[str(int(c))] = {"n": int(len(pos)), "n_flagged": int(fl.sum()),
                                      "flag_fraction": float(fl.mean()),
                                      "top_singular_value_ratio": float(svals[0] / max(svals[1], 1e-12))}
        return DetectionResult(self.name, flagged, scores, per_class, dict(self.params))
