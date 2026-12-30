"""Extraction of last-hidden-layer activations (the representation used by every detector)."""

from __future__ import annotations

import numpy as np
import torch

from src.data.preprocessing import MNIST_MEAN, MNIST_STD, normalize
from src.models.cnn import MnistCNN


def extract_activations(model: MnistCNN, x01: np.ndarray, device: torch.device | str = "cpu",
                        batch_size: int = 1000, mean: float = MNIST_MEAN, std: float = MNIST_STD) -> np.ndarray:
    """Return the (N, hidden_dim) post-ReLU activations of ``model.hidden`` for [0,1] images.

    The model is put in eval mode (dropout off) and gradients are disabled.
    """
    model.eval()
    feats = []
    with torch.no_grad():
        for start in range(0, len(x01), batch_size):
            xb = torch.from_numpy(normalize(np.asarray(x01[start:start + batch_size], dtype=np.float32), mean, std))
            feats.append(model.forward_features(xb.to(device)).cpu().numpy())
    if not feats:
        return np.zeros((0, model.hidden_dim), dtype=np.float32)
    return np.concatenate(feats).astype(np.float32)
