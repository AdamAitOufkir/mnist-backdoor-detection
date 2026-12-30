"""Training loop shared by every model (baseline, poisoned, repaired, oracle, rate study).

Using one function with one config guarantees the comparison between models is fair: only the
training DATA changes between experiments.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from src.data.preprocessing import make_loader
from src.models.cnn import MnistCNN
from src.utils import set_seed


def _make_optimizer(model: nn.Module, tcfg: dict[str, Any]) -> torch.optim.Optimizer:
    name = str(tcfg.get("optimizer", "adam")).lower()
    lr, wd = float(tcfg["learning_rate"]), float(tcfg.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer '{name}'.")


def run_epoch_eval(model: nn.Module, loader, device: torch.device, criterion: nn.Module) -> tuple[float, float]:
    """Mean loss and accuracy over a loader, in eval mode and without gradients."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total_loss += criterion(logits, yb).item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            n += xb.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def train_model(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                cfg: dict[str, Any], device: torch.device, logger: logging.Logger | None = None,
                seed: int | None = None, tag: str = "model") -> tuple[MnistCNN, dict[str, Any]]:
    """Train a NEW ``MnistCNN`` from scratch.

    Args:
        x_train, y_train: training images in [0,1] (N,1,28,28) and labels (possibly poisoned).
        x_val, y_val: clean validation partition (used for monitoring only, no model selection).
        cfg: full configuration (uses ``model``, ``training``, ``data.normalization``).
        device: torch device.
        seed: weight-init + shuffling seed (defaults to experiment.seed, identical for all models).
    Returns:
        (trained model in eval mode, history dict with per-epoch losses/accuracies and timing).
    """
    seed = int(cfg["experiment"]["seed"] if seed is None else seed)
    tcfg, norm = cfg["training"], cfg["data"]["normalization"]
    set_seed(seed)                                   # same initial weights for every model
    model = MnistCNN.from_config(cfg["model"]).to(device)
    optimizer = _make_optimizer(model, tcfg)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(x_train, y_train, int(tcfg["batch_size"]), True, seed, norm["mean"], norm["std"])
    train_eval_loader = make_loader(x_train, y_train, int(tcfg["eval_batch_size"]), False, seed,
                                    norm["mean"], norm["std"])
    val_loader = make_loader(x_val, y_val, int(tcfg["eval_batch_size"]), False, seed, norm["mean"], norm["std"])

    history: dict[str, Any] = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
                               "epoch_seconds": []}
    start = time.time()
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        t0 = time.time()
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        # Losses/accuracies are recomputed in eval mode at the end of each epoch so that the train
        # and validation curves are directly comparable (no dropout, same weights).
        tr_loss, tr_acc = run_epoch_eval(model, train_eval_loader, device, criterion)
        va_loss, va_acc = run_epoch_eval(model, val_loader, device, criterion)
        dt = time.time() - t0
        for k, v in zip(("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_seconds"),
                        (epoch, tr_loss, tr_acc, va_loss, va_acc, dt)):
            history[k].append(v)
        if logger:
            logger.info(f"[{tag}] epoch {epoch}/{tcfg['epochs']}  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  "
                        f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}  ({dt:.1f}s)")
    history["total_seconds"] = time.time() - start
    history["n_train"] = int(len(y_train))
    history["seed"] = seed
    model.eval()
    return model, history
