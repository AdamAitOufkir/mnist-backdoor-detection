"""IBM Adversarial Robustness Toolbox (ART) ``ActivationDefence`` integration.

Compatibility notes (verified at runtime against the installed ART version, see ``art_version``):
* ART's ``PyTorchClassifier`` derives ``layer_names`` from the model's top-level children and
  ``ActivationDefence`` analyses the LAST of them. We therefore wrap the CNN in
  :class:`src.models.cnn.ARTLastHiddenView`, whose last child is the 128-unit hidden layer.
* Images are passed in [0,1]; normalisation is delegated to ART via ``preprocessing=(mean, std)``,
  which is the same transform used everywhere else in the project.
* ART creates an unseeded ``MiniBatchKMeans``; we replace it by a seeded one with the same
  number of clusters, so results are reproducible.
If anything fails, the result is returned with ``status='unavailable'`` and the error message;
it is never replaced by another method's output.
"""

from __future__ import annotations

import logging
from importlib import metadata
from typing import Any

import numpy as np
import torch

from src.detection import DetectionResult
from src.models.cnn import ARTLastHiddenView, MnistCNN


def art_version() -> str:
    try:
        return metadata.version("adversarial-robustness-toolbox")
    except metadata.PackageNotFoundError:
        return "not installed"


def _unavailable(reason: str, n: int, params: dict[str, Any]) -> DetectionResult:
    return DetectionResult("art_activation_defence", np.zeros(n, dtype=bool), np.zeros(n), {}, params,
                           status="unavailable", error=reason)


def run_art_activation_defence(model: MnistCNN, x01: np.ndarray, labels: np.ndarray, cfg: dict[str, Any],
                               device: torch.device, seed: int,
                               logger: logging.Logger | None = None) -> list[DetectionResult]:
    """Run ART ActivationDefence. Returns the main result (configured analysis) and, when possible,
    a second result using ART's ``silhouette-scores`` analysis on the same clustering."""
    acfg = cfg["detection"]["art_activation_defence"]
    params = {k: acfg[k] for k in ("nb_clusters", "nb_dims", "reduce", "cluster_analysis")}
    params["art_version"] = art_version()
    n = len(labels)
    try:
        from art.defences.detector.poison import ActivationDefence
        from art.estimators.classification import PyTorchClassifier
        from sklearn.cluster import MiniBatchKMeans
    except ImportError as exc:
        return [_unavailable(f"ART import failed: {exc}", n, params)]

    norm = cfg["data"]["normalization"]
    num_classes = int(cfg["model"]["num_classes"])
    view = ARTLastHiddenView(model).to(device).eval()
    try:
        classifier = PyTorchClassifier(
            model=view, loss=torch.nn.CrossEntropyLoss(), input_shape=(1, 28, 28), nb_classes=num_classes,
            clip_values=(0.0, 1.0), preprocessing=(norm["mean"], norm["std"]),
            device_type="gpu" if device.type == "cuda" else "cpu")
        layer_names = list(classifier.layer_names or [])
        if not layer_names or layer_names[-1] != "hidden":
            return [_unavailable(f"Unexpected ART layer names {layer_names}; last must be 'hidden'.", n, params)]
        params["art_layer_names"] = layer_names
        y_onehot = np.eye(num_classes, dtype=np.float32)[labels]
        defence = ActivationDefence(classifier, x01.astype(np.float32), y_onehot)
        defence.set_params(nb_clusters=int(acfg["nb_clusters"]), nb_dims=int(acfg["nb_dims"]),
                           reduce=str(acfg["reduce"]), cluster_analysis=str(acfg["cluster_analysis"]))
        defence.clusterer = MiniBatchKMeans(n_clusters=int(acfg["nb_clusters"]), random_state=seed)
        try:
            report, is_clean = defence.detect_poison(nb_clusters=int(acfg["nb_clusters"]),
                                                     nb_dims=int(acfg["nb_dims"]), reduce=str(acfg["reduce"]),
                                                     cluster_analysis=str(acfg["cluster_analysis"]))
            params["execution_path"] = "official ActivationDefence.detect_poison"
        except ValueError as exc:
            # Known ART 1.20.x + NumPy >= 2 incompatibility: in ClusteringAnalyzer.analyze_by_relative_size the
            # REPORT line `cluster_id in poison_clusters` evaluates an empty ndarray as a bool and raises.
            # By then ART has already computed activations and clusters (defence.clusters_by_class). We apply
            # ART's own relative-size rule with ART's own ClusteringAnalyzer.assign_class, skipping only the
            # broken report construction. The original error is recorded.
            if "truth value of an empty array" not in str(exc) or str(acfg["cluster_analysis"]) != "relative-size" \
                    or not getattr(defence, "clusters_by_class", None):
                raise
            report, is_clean = _relative_size_compat(defence, labels, num_classes)
            params["execution_path"] = ("compatibility path: ART activations + ART clustering + ART assign_class "
                                        "(relative-size rule); ART report generation skipped")
            params["official_call_error"] = f"{type(exc).__name__}: {exc}"
            if logger:
                logger.warning(f"ART detect_poison raised a NumPy-2 incompatibility ({exc}); using ART's own "
                               f"clustering + relative-size assignment without the report step.")
    except Exception as exc:  # noqa: BLE001 - any ART failure is reported, never hidden
        if logger:
            logger.exception("ART ActivationDefence failed")
        return [_unavailable(f"{type(exc).__name__}: {exc}", n, params)]

    is_clean = np.asarray(is_clean, dtype=int)
    if is_clean.shape != (n,):
        return [_unavailable(f"ART returned is_clean of shape {is_clean.shape}, expected ({n},)", n, params)]

    def _per_class(assigned_clean_by_class) -> dict[str, Any]:
        out = {}
        for c, (clusters, assigned) in enumerate(zip(defence.clusters_by_class, assigned_clean_by_class)):
            clusters = np.asarray(clusters)
            if clusters.size == 0:
                continue
            out[str(c)] = {"n": int(clusters.size), "cluster_sizes": np.bincount(clusters).tolist(),
                           "n_flagged": int((np.asarray(assigned) == 0).sum())}
        return out

    flagged = is_clean == 0
    results = [DetectionResult("art_activation_defence", flagged, flagged.astype(float),
                               _per_class(defence.assigned_clean_by_class), dict(params),
                               extra={"art_report": _jsonable(report)})]
    # Same ART clustering, alternative ART heuristic (recorded for comparison only).
    try:
        rep2, assigned2 = defence.analyze_clusters(cluster_analysis="silhouette-scores")
        idx_by_class = [np.flatnonzero(labels == c) for c in range(num_classes)]
        flagged2 = np.zeros(n, dtype=bool)
        for c, assigned in enumerate(assigned2):
            assigned = np.asarray(assigned)
            if assigned.size:
                flagged2[idx_by_class[c][assigned == 0]] = True
        p2 = dict(params, cluster_analysis="silhouette-scores",
                  execution_path="official ActivationDefence.analyze_clusters(cluster_analysis='silhouette-scores') "
                                 "on the same ART clustering")
        p2.pop("official_call_error", None)
        results.append(DetectionResult("art_activation_defence_silhouette", flagged2, flagged2.astype(float),
                                       _per_class(assigned2), p2, extra={"art_report": _jsonable(rep2)}))
    except Exception as exc:  # noqa: BLE001
        results.append(DetectionResult("art_activation_defence_silhouette", np.zeros(n, dtype=bool), np.zeros(n),
                                       {}, dict(params, cluster_analysis="silhouette-scores"),
                                       status="unavailable", error=f"{type(exc).__name__}: {exc}"))
    return results


def _relative_size_compat(defence, labels: np.ndarray, num_classes: int,
                          size_threshold: float = 0.35) -> tuple[dict[str, Any], list[int]]:
    """Replicates ART's ``analyze_by_relative_size`` decision (round(pct, 2) < 0.35 -> poison) using ART's
    own clusters and ``ClusteringAnalyzer.assign_class``; builds the same is_clean list as detect_poison."""
    from art.defences.detector.poison.clustering_analyzer import ClusteringAnalyzer

    report: dict[str, Any] = {"cluster_analysis": "relative_size", "size_threshold": size_threshold,
                              "suspicious_clusters": 0, "note": "built by compatibility path"}
    assigned_by_class = []
    for i, clusters in enumerate(defence.clusters_by_class):
        clusters = np.asarray(clusters, dtype=int)
        if clusters.size == 0:
            assigned_by_class.append(np.zeros(0, dtype=int))
            continue
        sizes = np.bincount(clusters)
        pct = np.round(sizes / float(sizes.sum()), 2)
        poison = np.flatnonzero(pct < size_threshold)
        clean = np.flatnonzero(pct >= size_threshold)
        assigned_by_class.append(np.asarray(ClusteringAnalyzer.assign_class(clusters, clean, poison)))
        report[f"Class_{i}"] = {f"cluster_{k}": {"ptc_data_in_cluster": float(pct[k]),
                                                 "suspicious_cluster": bool(k in set(poison.tolist()))}
                                for k in range(len(sizes))}
        report["suspicious_clusters"] += int(poison.size)
    defence.assigned_clean_by_class = assigned_by_class
    idx_by_class = [np.flatnonzero(labels == c) for c in range(num_classes)]
    is_clean = [0] * len(labels)
    for assigned, idxs in zip(assigned_by_class, idx_by_class):
        for a, j in zip(assigned, idxs):
            if a == 1:
                is_clean[j] = 1
    return report, is_clean


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    return obj
