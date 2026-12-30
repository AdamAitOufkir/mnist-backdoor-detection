"""Activation Clustering detector (our implementation of Chen et al., 2018).

Idea: inside a class whose label was hijacked (here class 3), the network represents genuine 3s and
triggered 7s differently - the latter are recognised through "7-ness + trigger". The activations of
that class therefore split into two well-separated groups, one of them small.

Algorithm, for every class c (grouped by the GIVEN, possibly poisoned, training label):
    1. A_c  = last-hidden-layer activations of samples labelled c
    2. standardise features, PCA -> ``nb_dims`` dimensions
    3. KMeans(k=2) -> two clusters; record the smaller cluster's relative size f_c and the
       silhouette score s_c (how well separated the two clusters are)
Decision rule (fixed a priori, no ground truth involved):
    class c is suspicious  <=>  f_c < size_threshold  AND  robust_z(s_c) >= silhouette_z_threshold
    where robust_z(s_c) = (s_c - median_k s_k) / (1.4826 * MAD_k s_k) across the classes.
    Every sample in the smaller cluster of a suspicious class is flagged.
Anomaly score (for ranking / plots): distance to the large-cluster centroid minus distance to the
small-cluster centroid in PCA space, divided by the class's median distance (>0 = closer to small cluster).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.detection import DetectionResult


def robust_z(values: np.ndarray) -> np.ndarray:
    """Median/MAD z-score; robust to the very outliers we are trying to find."""
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med)) * 1.4826
    if mad < 1e-12:
        mad = np.std(values) if np.std(values) > 1e-12 else 1.0
    return (values - med) / mad


def cluster_class(acts: np.ndarray, nb_clusters: int, nb_dims: int, standardize: bool, seed: int,
                  n_init: int, silhouette_sample: int) -> dict[str, Any]:
    """Reduce + cluster the activations of one class. Returns labels, reduced data and diagnostics."""
    n = len(acts)
    x = StandardScaler().fit_transform(acts) if standardize else acts - acts.mean(0)
    # Constant (dead) ReLU units give NaN-free zeros after StandardScaler (sklearn handles var=0).
    dims = int(min(nb_dims, x.shape[1], max(n - 1, 1)))
    pca = PCA(n_components=dims, random_state=seed)
    z = pca.fit_transform(x)
    km = KMeans(n_clusters=nb_clusters, n_init=n_init, random_state=seed)
    labels = km.fit_predict(z)
    sizes = np.bincount(labels, minlength=nb_clusters)
    small = int(np.argmin(sizes))
    large = int(np.argmax(sizes))
    if len(np.unique(labels)) > 1:
        sil = float(silhouette_score(z, labels, sample_size=min(silhouette_sample, n), random_state=seed))
    else:
        sil = 0.0
    d_large = np.linalg.norm(z - km.cluster_centers_[large], axis=1)
    d_small = np.linalg.norm(z - km.cluster_centers_[small], axis=1)
    scale = np.median(d_large) if np.median(d_large) > 0 else 1.0
    return {"labels": labels, "reduced": z, "sizes": sizes.tolist(), "small_cluster": small,
            "small_fraction": float(sizes[small] / n), "silhouette": sil,
            "score": (d_large - d_small) / scale,
            "explained_variance": pca.explained_variance_ratio_.tolist()}


class ActivationClusteringDetector:
    """Label-aware activation clustering with a documented, ground-truth-free decision rule."""

    name = "activation_clustering"

    def __init__(self, nb_clusters: int = 2, nb_dims: int = 10, standardize: bool = True,
                 size_threshold: float = 0.35, silhouette_z_threshold: float = 3.0,
                 silhouette_sample: int = 4000, kmeans_n_init: int = 10, seed: int = 0) -> None:
        self.params = {"nb_clusters": nb_clusters, "nb_dims": nb_dims, "standardize": standardize,
                       "size_threshold": size_threshold, "silhouette_z_threshold": silhouette_z_threshold,
                       "silhouette_sample": silhouette_sample, "kmeans_n_init": kmeans_n_init, "seed": seed}

    @classmethod
    def from_config(cls, det_cfg: dict[str, Any], seed: int) -> "ActivationClusteringDetector":
        c = det_cfg["activation_clustering"]
        return cls(int(c["nb_clusters"]), int(c["nb_dims"]), bool(c["standardize"]), float(c["size_threshold"]),
                   float(c["silhouette_z_threshold"]), int(c["silhouette_sample"]), int(c["kmeans_n_init"]), seed)

    def detect(self, activations: np.ndarray, labels: np.ndarray) -> DetectionResult:
        """Run the detector. ``labels`` are the GIVEN training labels (possibly poisoned)."""
        p = self.params
        n = len(labels)
        flagged = np.zeros(n, dtype=bool)
        scores = np.zeros(n, dtype=float)
        per_class: dict[str, Any] = {}
        classes = np.unique(labels)
        results = {}
        for c in classes:
            pos = np.flatnonzero(labels == c)
            if len(pos) < 2 * p["nb_clusters"]:
                continue
            res = cluster_class(activations[pos], p["nb_clusters"], p["nb_dims"], p["standardize"], p["seed"],
                                p["kmeans_n_init"], p["silhouette_sample"])
            results[int(c)] = (pos, res)
            scores[pos] = res["score"]
        sils = np.array([results[c][1]["silhouette"] for c in sorted(results)])
        zs = dict(zip(sorted(results), robust_z(sils))) if len(sils) else {}
        for c in sorted(results):
            pos, res = results[c]
            is_susp = bool(res["small_fraction"] < p["size_threshold"] and zs[c] >= p["silhouette_z_threshold"])
            if is_susp:
                flagged[pos[res["labels"] == res["small_cluster"]]] = True
            per_class[str(c)] = {"n": int(len(pos)), "cluster_sizes": res["sizes"],
                                 "small_fraction": res["small_fraction"], "silhouette": res["silhouette"],
                                 "silhouette_robust_z": float(zs[c]), "suspicious": is_susp,
                                 "n_flagged": int((res["labels"] == res["small_cluster"]).sum()) if is_susp else 0,
                                 "pca_explained_variance": res["explained_variance"][:3]}
        out = DetectionResult(self.name, flagged, scores, per_class, dict(p))
        out.extra["cluster_results"] = results  # kept in memory for plotting (not serialised)
        return out
