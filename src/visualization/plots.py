"""All project figures. Every function takes real arrays/metrics and writes one PNG.

The Agg backend is forced so plotting works on headless machines (servers, WSL, CI).
Palette: validated categorical slots (blue / orange / aqua ...) in a fixed order; sequential
single-hue maps for magnitudes (confusion matrices).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

# Fixed categorical order (validated palette). Colour follows the entity, never its rank.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLORS = {"baseline": SERIES[0], "poisoned": SERIES[1], "repaired": SERIES[2],
                "oracle": SERIES[6]}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": False, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "font.family": "DejaVu Sans",
    "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 110,
})


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _img(ax, img: np.ndarray, title: str | None = None, color: str = INK) -> None:
    ax.imshow(np.squeeze(img), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=color, fontweight="normal")


def _model_color(name: str) -> str:
    for key, col in MODEL_COLORS.items():
        if name.startswith(key):
            return col
    return SERIES[4]


# --------------------------------------------------------------------------- Phase 1
def plot_sample_images(x: np.ndarray, y: np.ndarray, path: Path, per_class: int = 8) -> Path:
    """Grid: first ``per_class`` training images of each digit (deterministic, not cherry-picked)."""
    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 0.9, 10 * 0.95))
    for c in range(10):
        idx = np.flatnonzero(y == c)[:per_class]
        for j in range(per_class):
            ax = axes[c, j]
            if j < len(idx):
                _img(ax, x[idx[j]])
            else:
                ax.axis("off")
            if j == 0:
                ax.set_ylabel(str(c), rotation=0, labelpad=10, fontsize=10)
                ax.yaxis.set_visible(True); ax.set_yticks([])
    fig.suptitle("MNIST training samples (first images of each class)", fontweight="bold")
    return _save(fig, path)


def plot_class_distribution(counts: dict[str, Sequence[int]], path: Path,
                            title: str = "Class distribution per partition") -> Path:
    """Grouped bars: one series per partition (train / val / test or before / after)."""
    names = list(counts)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.8 / len(names)
    x = np.arange(10)
    for i, name in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * width, counts[name], width * 0.92, color=SERIES[i], label=name,
               zorder=3)
    ax.set_xticks(x); ax.set_xlabel("Digit class"); ax.set_ylabel("Number of images")
    ax.yaxis.grid(True, zorder=0); ax.set_title(title)
    ax.legend(frameon=False, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, -0.15))
    return _save(fig, path)


def plot_architecture(arch_rows: list[dict[str, Any]], n_params: int, path: Path) -> Path:
    """Box diagram of the CNN built from the REAL layer table (shapes from a forward pass)."""
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set_xlim(0, len(arch_rows) + 1.2); ax.set_ylim(0, 3); ax.axis("off")
    block_col = {"features": SERIES[0], "hidden": SERIES[1], "head": SERIES[2]}
    _add_box(ax, 0.1, "Input", "1x28x28", "#9a9993")
    for i, row in enumerate(arch_rows, start=1):
        shape = "x".join(str(s) for s in row["output_shape"])
        _add_box(ax, i + 0.1, row["type"], shape, block_col[row["block"]], row["params"])
        ax.annotate("", xy=(i + 0.1, 1.5), xytext=(i - 0.1 + 0.0, 1.5),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    for x0, (blk, col) in zip((0.2, 3.4, 8.4), block_col.items()):
        ax.add_patch(Rectangle((x0, 0.12), 0.25, 0.22, color=col))
        label = {"features": "Feature extractor (conv)", "hidden": "Last hidden layer (128-d, analysed by detectors)",
                 "head": "Classification head (logits)"}[blk]
        ax.text(x0 + 0.35, 0.23, label, va="center", fontsize=8.5, color=INK2)
    ax.set_title(f"MnistCNN architecture - {n_params:,} trainable parameters", loc="left")
    return _save(fig, path)


def _add_box(ax, x: float, name: str, shape: str, color: str, params: int | None = None) -> None:
    ax.add_patch(FancyBboxPatch((x, 0.8), 0.8, 1.4, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="none", alpha=0.9))
    ax.text(x + 0.4, 1.85, name, ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    ax.text(x + 0.4, 1.45, shape, ha="center", va="center", fontsize=7, color="white")
    if params:
        ax.text(x + 0.4, 1.05, f"{params:,} p", ha="center", va="center", fontsize=6.5, color="white")


def plot_training_curves(history: dict[str, Any], path: Path, title: str) -> Path:
    """Loss and accuracy per epoch for train and validation (two panels, one axis each)."""
    ep = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, lab in ((axes[0], "loss", "Cross-entropy loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(ep, history[f"train_{key}"], "-o", color=SERIES[0], lw=2, ms=5, label="train")
        ax.plot(ep, history[f"val_{key}"], "-o", color=SERIES[1], lw=2, ms=5, label="validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel(lab); ax.yaxis.grid(True); ax.set_xticks(ep)
        ax.legend(frameon=False)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, path: Path, title: str, labels: Sequence[str] | None = None,
                          normalize: bool = False, highlight: tuple[int, int] | None = None) -> Path:
    cm = np.asarray(cm)
    data = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    n = cm.shape[0]
    fig, ax = plt.subplots(figsize=(5.6 if n > 2 else 4.2, 4.8 if n > 2 else 3.6))
    sns.heatmap(data, annot=cm, fmt="d", cmap="Blues", cbar=False, ax=ax, square=True,
                xticklabels=labels or range(n), yticklabels=labels or range(n), linewidths=0.5,
                linecolor=SURFACE, annot_kws={"fontsize": 7 if n > 2 else 11})
    if highlight is not None:
        r, c = highlight
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False, ec=SERIES[1], lw=2.2))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    return _save(fig, path)


def plot_confusion_grid(cms: dict[str, np.ndarray], path: Path, highlight: tuple[int, int] | None = None) -> Path:
    """Side-by-side confusion matrices of several models (row-normalised colour, raw counts)."""
    k = len(cms)
    fig, axes = plt.subplots(1, k, figsize=(5.0 * k, 4.8))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        cm = np.asarray(cm)
        sns.heatmap(cm / np.maximum(cm.sum(1, keepdims=True), 1), annot=cm, fmt="d", cmap="Blues", cbar=False,
                    ax=ax, square=True, annot_kws={"fontsize": 6.5}, linewidths=0.4, linecolor=SURFACE)
        if highlight is not None:
            ax.add_patch(Rectangle((highlight[1], highlight[0]), 1, 1, fill=False, ec=SERIES[1], lw=2))
        ax.set_title(f"{name} model (clean test set)"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- Phase 2
def plot_poison_examples(x_clean: np.ndarray, x_poison: np.ndarray, y_orig: np.ndarray, y_new: np.ndarray,
                         indices: np.ndarray, path: Path, n: int = 8) -> Path:
    """Top row: original images; bottom row: the same images after poisoning (first n poisoned indices)."""
    idx = np.asarray(indices)[:n]
    fig, axes = plt.subplots(2, len(idx), figsize=(1.4 * len(idx), 3.8))
    axes = np.atleast_2d(axes)
    for j, i in enumerate(idx):
        _img(axes[0, j], x_clean[i], f"#{i}\nlabel {y_orig[i]}")
        _img(axes[1, j], x_poison[i], f"label {y_new[i]}", color=SERIES[1])
    axes[0, 0].set_ylabel("original", fontsize=9); axes[1, 0].set_ylabel("poisoned", fontsize=9)
    for ax in axes[:, 0]:
        ax.yaxis.set_visible(True); ax.set_yticks([])
    fig.suptitle("Dirty-label poisoning: trigger added + label 7 -> 3 (first poisoned samples by index)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def plot_trigger_placement(img_clean: np.ndarray, img_trig: np.ndarray, trigger_mask: np.ndarray, path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    _img(axes[0], img_clean, "Original (clean)")
    _img(axes[1], img_trig, "With trigger")
    diff = np.squeeze(img_trig) - np.squeeze(img_clean)
    axes[2].imshow(np.squeeze(img_trig), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    rows, cols = np.nonzero(trigger_mask)
    axes[2].add_patch(Rectangle((cols.min() - 0.5, rows.min() - 0.5), np.ptp(cols) + 1, np.ptp(rows) + 1,
                                fill=False, ec=SERIES[1], lw=2))
    axes[2].set_xticks(np.arange(-0.5, 28, 1), minor=True); axes[2].set_yticks(np.arange(-0.5, 28, 1), minor=True)
    axes[2].grid(which="minor", color="#555", lw=0.3); axes[2].tick_params(which="both", length=0)
    axes[2].set_xticks([0, 27]); axes[2].set_yticks([0, 27])
    axes[2].set_title(f"Trigger location: rows {rows.min()}-{rows.max()}, cols {cols.min()}-{cols.max()}\n"
                      f"{int(trigger_mask.sum())} pixels changed, max |delta| = {np.abs(diff).max():.2f}", fontsize=8,
                      fontweight="normal")
    fig.tight_layout()
    return _save(fig, path)


def plot_triggered_predictions(x_clean: np.ndarray, x_trig: np.ndarray, preds: dict[str, tuple[np.ndarray, np.ndarray]],
                               path: Path, target: int, n: int = 10) -> Path:
    """For the first ``n`` source-class test images (by index, no selection): clean vs triggered predictions
    of each model. Titles in orange mark an attack success (prediction == target)."""
    k = len(preds)
    fig, axes = plt.subplots(2, n, figsize=(1.35 * n, 3.8))
    for j in range(n):
        lines_c = " ".join(f"{m[0].upper()}:{p[0][j]}" for m, p in preds.items())
        lines_t = " ".join(f"{m[0].upper()}:{p[1][j]}" for m, p in preds.items())
        success = any(p[1][j] == target for p in preds.values())
        _img(axes[0, j], x_clean[j], lines_c)
        _img(axes[1, j], x_trig[j], lines_t, color=SERIES[1] if success else INK)
    axes[0, 0].set_ylabel("clean", fontsize=9); axes[1, 0].set_ylabel("triggered", fontsize=9)
    for ax in axes[:, 0]:
        ax.yaxis.set_visible(True); ax.set_yticks([])
    legend = ", ".join(f"{m[0].upper()} = {m}" for m in preds)
    fig.suptitle(f"Predictions on the first {n} test images of the source class ({legend})", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_attack_outcomes(x_trig: np.ndarray, trig_pred: np.ndarray, target: int, path: Path, n: int = 8,
                         title: str = "") -> Path:
    """Successful (pred == target) and unsuccessful attacks: the first n of each, in index order."""
    succ = np.flatnonzero(trig_pred == target)[:n]
    fail = np.flatnonzero(trig_pred != target)[:n]
    fig, axes = plt.subplots(2, n, figsize=(1.35 * n, 3.6))
    for row, (idxs, lab) in enumerate(((succ, "success"), (fail, "failure"))):
        for j in range(n):
            ax = axes[row, j]
            if j < len(idxs):
                _img(ax, x_trig[idxs[j]], f"pred {trig_pred[idxs[j]]}", color=SERIES[1] if row == 0 else INK)
            else:
                ax.axis("off")
        axes[row, 0].set_ylabel(f"{lab}\n({(trig_pred == target).sum() if row == 0 else (trig_pred != target).sum()})",
                                fontsize=9)
        axes[row, 0].yaxis.set_visible(True)
    fig.suptitle(title or "Attack outcomes on triggered source-class test images (first of each, index order)",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- Phase 3
def plot_pca_clusters(reduced: np.ndarray, cluster_labels: np.ndarray, small_cluster: int, is_poison: np.ndarray,
                      path: Path, cls: int, silhouette: float) -> Path:
    """Left: KMeans clusters (what the detector sees). Right: ground truth (post-hoc only)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True)
    z = reduced[:, :2]
    small = cluster_labels == small_cluster
    axes[0].scatter(z[~small, 0], z[~small, 1], s=5, c=SERIES[0], alpha=0.45, lw=0, label=f"large cluster ({(~small).sum()})")
    axes[0].scatter(z[small, 0], z[small, 1], s=8, c=SERIES[1], alpha=0.8, lw=0, label=f"small cluster ({small.sum()})")
    axes[0].set_title(f"KMeans (k=2) on class {cls} activations - silhouette {silhouette:.3f}")
    axes[1].scatter(z[~is_poison, 0], z[~is_poison, 1], s=5, c=SERIES[2], alpha=0.45, lw=0,
                    label=f"genuine ({(~is_poison).sum()})")
    axes[1].scatter(z[is_poison, 0], z[is_poison, 1], s=8, c=SERIES[7], alpha=0.85, lw=0,
                    label=f"truly poisoned ({is_poison.sum()})")
    axes[1].set_title("Ground truth (used ONLY for evaluation)")
    for ax in axes:
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.legend(frameon=False, markerscale=2.5, fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_pca_all_classes(acts: np.ndarray, labels: np.ndarray, is_poison: np.ndarray, path: Path, seed: int,
                         max_points: int = 6000) -> Path:
    """Global 2-D PCA of the last-hidden-layer activations, coloured by given label; poisoned samples ringed."""
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)
    keep = np.union1d(rng.choice(len(labels), size=min(max_points, len(labels)), replace=False),
                      np.flatnonzero(is_poison))
    z = PCA(2, random_state=seed).fit_transform(acts[keep])
    lab, poi = labels[keep], is_poison[keep]
    pal = sns.color_palette("tab10", 10)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for c in range(10):
        m = (lab == c) & ~poi
        ax.scatter(z[m, 0], z[m, 1], s=4, color=pal[c], alpha=0.35, lw=0)
        cx, cy = np.median(z[m, 0]), np.median(z[m, 1])
        ax.text(cx, cy, str(c), fontsize=13, fontweight="bold", ha="center", va="center", color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.scatter(z[poi, 0], z[poi, 1], s=22, facecolors="none", edgecolors=INK, lw=0.9,
               label=f"truly poisoned (label 3, digit 7) - {poi.sum()}")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.legend(frameon=False, loc="best", fontsize=8)
    ax.set_title("Last-hidden-layer activations of the poisoned model (PCA, coloured by training label)")
    return _save(fig, path)


def plot_class_silhouettes(per_class: dict[str, Any], path: Path, z_threshold: float, size_threshold: float) -> Path:
    classes = sorted(per_class, key=int)
    sil = [per_class[c]["silhouette"] for c in classes]
    frac = [per_class[c]["small_fraction"] for c in classes]
    susp = [per_class[c]["suspicious"] for c in classes]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    cols = [SERIES[1] if s else SERIES[0] for s in susp]
    axes[0].bar(classes, sil, color=cols, zorder=3); axes[0].yaxis.grid(True, zorder=0)
    axes[0].set_xlabel("Training label"); axes[0].set_ylabel("Silhouette score (k=2)")
    axes[0].set_title(f"Cluster separation per class (flag: robust z >= {z_threshold:g})")
    axes[1].bar(classes, frac, color=cols, zorder=3); axes[1].yaxis.grid(True, zorder=0)
    axes[1].axhline(size_threshold, color=INK2, ls="--", lw=1)
    axes[1].text(-0.45, size_threshold + 0.004, f"size threshold {size_threshold:g}", va="bottom", ha="left",
                 fontsize=8, color=INK2, bbox=dict(fc=SURFACE, ec="none", pad=1))
    axes[1].set_xlabel("Training label"); axes[1].set_ylabel("Relative size of smaller cluster")
    axes[1].set_title("Smaller-cluster size per class")
    for ax in axes:
        for i, s in enumerate(susp):
            if s:
                ax.text(i, ax.get_ylim()[1] * 0.97, "suspicious", ha="center", va="top", fontsize=7.5, color=INK)
    fig.tight_layout()
    return _save(fig, path)


def plot_score_histogram(scores: np.ndarray, is_poison: np.ndarray, labels: np.ndarray, cls: int, threshold: float,
                         path: Path, title: str) -> Path:
    m = labels == cls
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(scores[m].min(), scores[m].max(), 60)
    ax.hist(scores[m & ~is_poison], bins=bins, color=SERIES[0], alpha=0.85, label="genuine", zorder=3)
    ax.hist(scores[m & is_poison], bins=bins, color=SERIES[1], alpha=0.85, label="truly poisoned", zorder=3)
    ax.axvline(threshold, color=INK, ls="--", lw=1)
    ax.text(threshold, ax.get_ylim()[1] * 0.9, f" threshold {threshold:g}", fontsize=8)
    ax.set_yscale("log"); ax.yaxis.grid(True, zorder=0)
    ax.set_xlabel("Anomaly score"); ax.set_ylabel("Count (log)"); ax.set_title(title)
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_sample_strip(x: np.ndarray, groups: dict[str, np.ndarray], captions: dict[str, list[str]], path: Path,
                      title: str, n: int = 10) -> Path:
    """Rows of example images (e.g. flagged-poisoned, false positives, false negatives)."""
    k = len(groups)
    fig, axes = plt.subplots(k, n, figsize=(1.3 * n, 1.75 * k + 0.4))
    axes = np.atleast_2d(axes)
    for r, (name, idx) in enumerate(groups.items()):
        for j in range(n):
            ax = axes[r, j]
            if j < len(idx):
                _img(ax, x[idx[j]], captions[name][j])
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel(f"{name}\n(n={len(idx)})" if len(idx) else f"{name}\n(none)", fontsize=8)
        axes[r, 0].yaxis.set_visible(True); axes[r, 0].set_yticks([])
        if not len(idx):
            axes[r, 0].axis("on"); axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
            for s in axes[r, 0].spines.values():
                s.set_visible(False)
    fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_detection_comparison(det_metrics: dict[str, dict[str, Any]], path: Path) -> Path:
    names = [n for n, m in det_metrics.items() if m.get("status", "ok") == "ok"]
    metrics = ["precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(max(7, 1.9 * len(names)), 3.8))
    width = 0.26
    x = np.arange(len(names))
    for i, met in enumerate(metrics):
        vals = [det_metrics[n][met] for n in names]
        bars = ax.bar(x + (i - 1) * width, vals, width * 0.92, color=SERIES[i], label=met, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylim(0, 1.12); ax.yaxis.grid(True, zorder=0); ax.set_ylabel("Score")
    ax.set_title("Detection quality per method (positive = truly poisoned)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    return _save(fig, path)


# --------------------------------------------------------------------------- Phase 4/5
def plot_removed_per_class(report: dict[str, Any], path: Path, title: str) -> Path:
    poisoned = np.zeros(10, dtype=int)
    legit = np.asarray(report["legitimate_removed_per_class"])
    given = np.asarray(report["removed_per_given_label"])
    poisoned = given - legit
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(10)
    ax.bar(x, legit, 0.7, color=SERIES[0], label="legitimate removed", zorder=3)
    ax.bar(x, poisoned, 0.7, bottom=legit, color=SERIES[1], label="poisoned removed", zorder=3,
           edgecolor=SURFACE, linewidth=1)
    for i in range(10):
        if given[i]:
            ax.text(i, given[i], str(given[i]), ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x); ax.set_xlabel("Training label (as seen by the defender)"); ax.set_ylabel("Samples removed")
    ax.yaxis.grid(True, zorder=0); ax.set_title(title); ax.legend(frameon=False)
    return _save(fig, path)


def plot_model_comparison(rows: list[dict[str, Any]], path: Path, title: str) -> Path:
    """Two panels (never a dual axis): clean accuracy and ASR for each model."""
    names = [r["model"] for r in rows]
    cols = [_model_color(n) for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(max(9, 2.2 * len(names)), 3.9))
    for ax, key, lab in ((axes[0], "clean_accuracy", "Clean test accuracy"), (axes[1], "asr", "Attack Success Rate")):
        vals = [r[key] * 100 for r in rows]
        bars = ax.bar(range(len(names)), vals, 0.6, color=cols, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
        ax.set_ylim(0, 110); ax.yaxis.grid(True, zorder=0); ax.set_ylabel(f"{lab} (%)"); ax.set_title(lab)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_poison_rate_study(rows: list[dict[str, Any]], path: Path) -> Path:
    """Effect of the poisoning rate on clean accuracy, ASR (poisoned & repaired) and detection F1."""
    rates = [r["poison_rate"] * 100 for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    specs = [("clean_accuracy", "Clean accuracy (%)"), ("asr", "ASR (%)")]
    for ax, (key, lab) in zip(axes[:2], specs):
        ax.plot(rates, [r[f"poisoned_{key}"] * 100 for r in rows], "-o", color=MODEL_COLORS["poisoned"], lw=2, ms=8,
                label="poisoned")
        ax.plot(rates, [r[f"repaired_{key}"] * 100 for r in rows], "-o", color=MODEL_COLORS["repaired"], lw=2, ms=8,
                label="repaired")
        ax.set_xlabel("Poisoning rate (% of class-7 training images)"); ax.set_ylabel(lab); ax.set_xticks(rates)
        ax.yaxis.grid(True); ax.legend(frameon=False)
    axes[2].plot(rates, [r["detection_f1"] for r in rows], "-o", color=SERIES[6], lw=2, ms=8, label="F1")
    axes[2].plot(rates, [r["detection_recall"] for r in rows], "-s", color=SERIES[3], lw=2, ms=8, label="recall")
    axes[2].set_xlabel("Poisoning rate (%)"); axes[2].set_ylabel("Detection score"); axes[2].set_ylim(0, 1.05)
    axes[2].set_xticks(rates); axes[2].yaxis.grid(True); axes[2].legend(frameon=False)
    axes[0].set_title("Clean accuracy"); axes[1].set_title("Attack success rate"); axes[2].set_title("Detection (primary)")
    fig.tight_layout()
    return _save(fig, path)


def plot_seed_study(rows: list[dict[str, Any]], path: Path) -> Path:
    """Left: images flagged per seed, split into poisoned and clean. Right: attack success after the repair."""
    x = np.arange(len(rows))
    tp = np.array([r["tp"] for r in rows])
    fp = np.array([r["fp"] for r in rows])
    asr = np.array([100 * r["repaired_asr"] for r in rows])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.bar(x, tp, 0.55, color=SERIES[1], label="poisoned (correctly flagged)", zorder=3)
    left.bar(x, fp, 0.55, bottom=tp, color=SERIES[0], label="clean (flagged by mistake)", zorder=3,
             edgecolor=SURFACE, linewidth=1)
    top = max(int((tp + fp).max()), 1)
    for i in x:
        left.text(i, tp[i] + fp[i] + 0.015 * top, f"{tp[i]:,} + {fp[i]:,}", ha="center", va="bottom", fontsize=8,
                  color=INK2)
    left.set_ylim(0, top * 1.12)
    left.set_ylabel("Training images flagged"); left.set_title("What the detector flagged")
    left.legend(frameon=False, ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    right.bar(x, asr, 0.55, color=MODEL_COLORS["repaired"], zorder=3)
    top = max(float(asr.max()), 1.0)
    for i in x:
        right.text(i, asr[i] + 0.015 * top, f"{asr[i]:.1f}%", ha="center", va="bottom", fontsize=8, color=INK2)
    right.set_ylim(0, top * 1.12)
    right.set_ylabel("Attack success rate (%)")
    right.set_title(f"Attack success after repair (before: {100 * min(r['poisoned_asr'] for r in rows):.1f}% or more)")
    for ax in (left, right):
        ax.set_xticks(x); ax.set_xticklabels([f"seed {r['seed']}" for r in rows]); ax.yaxis.grid(True, zorder=0)
        ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    return _save(fig, path)


def plot_demo_sequence(img_clean: np.ndarray, img_trig: np.ndarray, preds: dict[str, tuple[int, float]],
                       path: Path, header: str) -> Path:
    """Demo figure: original, triggered, and the triggered-image prediction of each model."""
    fig, axes = plt.subplots(1, 2 + len(preds), figsize=(2.6 * (2 + len(preds)), 3.2))
    _img(axes[0], img_clean, "1. original test digit")
    _img(axes[1], img_trig, "2. same digit + trigger")
    for ax, (name, (pred, conf)) in zip(axes[2:], preds.items()):
        _img(ax, img_trig, f"{name} model\npredicts {pred} ({conf:.1%})",
             color=SERIES[1] if name.startswith("poisoned") else INK)
    fig.suptitle(header, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)
