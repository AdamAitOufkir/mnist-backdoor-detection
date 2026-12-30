"""Inference helpers (always ``model.eval()`` + ``torch.no_grad()``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from src.data.preprocessing import MNIST_MEAN, MNIST_STD, normalize
from src.evaluation.metrics import accuracy, attack_success_rate, confusion


def predict(model: nn.Module, x01: np.ndarray, device: torch.device | str = "cpu", batch_size: int = 1000,
            mean: float = MNIST_MEAN, std: float = MNIST_STD) -> tuple[np.ndarray, np.ndarray]:
    """Predicted labels and softmax probabilities for [0,1] images (normalised internally)."""
    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for start in range(0, len(x01), batch_size):
            xb = torch.from_numpy(normalize(np.asarray(x01[start:start + batch_size], dtype=np.float32), mean, std))
            p = torch.softmax(model(xb.to(device)), dim=1).cpu().numpy()
            probs.append(p)
            preds.append(p.argmax(1))
    if not preds:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 10), dtype=np.float32)
    return np.concatenate(preds).astype(np.int64), np.concatenate(probs)


def evaluate_model(model: nn.Module, x_test: np.ndarray, y_test: np.ndarray, x_triggered: np.ndarray,
                   target_class: int, device: torch.device | str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Clean accuracy + confusion matrix on the clean test set, and ASR on the triggered copy."""
    norm = cfg["data"]["normalization"]
    bs = int(cfg["training"]["eval_batch_size"])
    y_pred, _ = predict(model, x_test, device, bs, norm["mean"], norm["std"])
    trig_pred, _ = predict(model, x_triggered, device, bs, norm["mean"], norm["std"])
    n_classes = int(cfg["model"]["num_classes"])
    cm = confusion(y_test, y_pred, n_classes)
    per_class = (np.diag(cm) / np.maximum(cm.sum(1), 1)).tolist()
    src = int(cfg["attack"]["source_class"])
    src_mask = y_test == src
    return {
        "clean_accuracy": accuracy(y_test, y_pred),
        "n_test": int(len(y_test)),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
        "asr": attack_success_rate(trig_pred, target_class),
        "n_asr_eligible": int(len(trig_pred)),
        "n_asr_success": int((trig_pred == target_class).sum()),
        # Context: how often CLEAN source images are already predicted as the target class.
        "clean_source_to_target_rate": float((y_pred[src_mask] == target_class).mean()) if src_mask.any() else 0.0,
        "triggered_source_accuracy": float((trig_pred == src).mean()) if len(trig_pred) else 0.0,
        "triggered_predictions_histogram": np.bincount(trig_pred, minlength=n_classes).tolist(),
        "_y_pred": y_pred, "_trig_pred": trig_pred,
    }
