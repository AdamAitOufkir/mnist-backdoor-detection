"""Lightweight CNN for MNIST and helpers to save / load / expose it to ART.

Architecture (input 1x28x28, already normalised):

    features : Conv(1->32, 3x3, pad 1) -> ReLU -> MaxPool 2  => 32x14x14
               Conv(32->64, 3x3, pad 1) -> ReLU -> MaxPool 2 => 64x7x7
    hidden   : Flatten (3136) -> Linear(3136->128) -> ReLU   => 128   <- "last hidden layer"
    head     : Dropout(0.25) -> Linear(128->10)               => 10 logits
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class MnistCNN(nn.Module):
    """Two conv blocks + one 128-unit hidden layer + linear classifier."""

    def __init__(self, in_channels: int = 1, conv_channels: tuple[int, int] = (32, 64),
                 hidden_dim: int = 128, dropout: float = 0.25, num_classes: int = 10) -> None:
        super().__init__()
        c1, c2 = conv_channels
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.hidden = nn.Sequential(nn.Flatten(), nn.Linear(c2 * 7 * 7, hidden_dim), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))
        self.hidden_dim = hidden_dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Activations of the last hidden layer (post-ReLU), shape (N, hidden_dim)."""
        return self.hidden(self.features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "MnistCNN":
        return cls(in_channels=int(model_cfg["in_channels"]), conv_channels=tuple(model_cfg["conv_channels"]),
                   hidden_dim=int(model_cfg["hidden_dim"]), dropout=float(model_cfg["dropout"]),
                   num_classes=int(model_cfg["num_classes"]))


class ARTLastHiddenView(nn.Module):
    """Same computation as ``MnistCNN`` but with children registered so the LAST one is ``hidden``.

    ART's PyTorchClassifier derives ``layer_names`` from the top-level children in registration order,
    and ``ActivationDefence`` always analyses the last of them. Registering ``head`` first makes ART
    hook the last hidden layer (128-d) instead of the logits, which is what the method requires.
    Parameters are shared with the wrapped model (no copy).
    """

    def __init__(self, model: MnistCNN) -> None:
        super().__init__()
        self.head = model.head
        self.features = model.features
        self.hidden = model.hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(self.features(x)))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def describe_architecture(model: MnistCNN) -> list[dict[str, Any]]:
    """Layer-by-layer table (name, type, output shape, #params) obtained with a real forward pass."""
    rows: list[dict[str, Any]] = []
    x = torch.zeros(1, 1, 28, 28)
    model_was_training = model.training
    model.eval()
    with torch.no_grad():
        for block_name in ("features", "hidden", "head"):
            for i, layer in enumerate(getattr(model, block_name)):
                x = layer(x)
                rows.append({"block": block_name, "layer": f"{block_name}.{i}", "type": layer.__class__.__name__,
                             "output_shape": list(x.shape[1:]),
                             "params": int(sum(p.numel() for p in layer.parameters()))})
    model.train(model_was_training)
    return rows


def save_model(model: MnistCNN, path: Path, model_cfg: dict[str, Any], extra: dict[str, Any] | None = None) -> Path:
    """Save weights + the architecture config needed to rebuild the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model_config": dict(model_cfg), "extra": extra or {}}, path)
    return path


def load_model(path: Path, device: torch.device | str = "cpu") -> MnistCNN:
    """Rebuild a model from a checkpoint written by :func:`save_model`; returns it in eval mode."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}. Run scripts/run_pipeline.py first.")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MnistCNN.from_config(ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model
