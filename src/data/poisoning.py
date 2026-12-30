"""Low-level poisoning primitives: trigger stamping and poisoned-dataset construction.

All functions are pure: they never modify their inputs in place, so the clean training set
remains an immutable reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TriggerSpec:
    """A solid square trigger stamped in one corner, on the [0, 1] pixel scale."""
    size: int = 3
    corner: str = "bottom_right"
    margin: int = 1
    value: float = 1.0

    @classmethod
    def from_config(cls, trig_cfg: dict[str, Any]) -> "TriggerSpec":
        return cls(size=int(trig_cfg["size"]), corner=str(trig_cfg["corner"]),
                   margin=int(trig_cfg["margin"]), value=float(trig_cfg["value"]))

    def slices(self, height: int = 28, width: int = 28) -> tuple[slice, slice]:
        """Row/column slices covered by the trigger."""
        s, m = self.size, self.margin
        rows = slice(m, m + s) if self.corner.startswith("top") else slice(height - m - s, height - m)
        cols = slice(m, m + s) if self.corner.endswith("left") else slice(width - m - s, width - m)
        return rows, cols

    def mask(self, height: int = 28, width: int = 28) -> np.ndarray:
        """Boolean (H, W) mask of trigger pixels."""
        m = np.zeros((height, width), dtype=bool)
        r, c = self.slices(height, width)
        m[r, c] = True
        return m


def apply_trigger(images01: np.ndarray, trigger: TriggerSpec) -> np.ndarray:
    """Return a COPY of ``images01`` (N,1,H,W) or (N,H,W) with the trigger stamped on every image."""
    if images01.min() < 0.0 or images01.max() > 1.0:
        raise ValueError("apply_trigger expects un-normalised images in [0, 1]; the trigger must be "
                         "added BEFORE normalisation.")
    out = np.array(images01, copy=True)
    h, w = out.shape[-2:]
    r, c = trigger.slices(h, w)
    out[..., r, c] = trigger.value
    return out


def select_poison_indices(labels: np.ndarray, source_class: int, poison_rate: float,
                          seed: int) -> tuple[np.ndarray, int, int]:
    """Choose which source-class training samples to poison.

    Convention: rate denominator = number of TRAINING samples whose
    label is ``source_class``. numerator = round(rate * denominator), at least 1.

    Returns:
        (sorted positions into ``labels``, numerator, denominator)
    """
    source_pos = np.flatnonzero(np.asarray(labels) == source_class)
    denominator = int(source_pos.size)
    if denominator == 0:
        raise ValueError(f"No training samples of source class {source_class}.")
    numerator = max(1, int(round(poison_rate * denominator)))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(source_pos, size=numerator, replace=False)
    return np.sort(chosen), numerator, denominator


@dataclass
class PoisonedDataset:
    """A poisoned copy of the training set plus everything needed for post-hoc evaluation.

    ``poison_mask`` / ``poison_indices`` are the GROUND TRUTH. They must only be used to *score*
    detectors, never as detector input.
    """
    x: np.ndarray
    y: np.ndarray
    y_original: np.ndarray
    poison_mask: np.ndarray
    poison_indices: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def create_poisoned_dataset(x_clean: np.ndarray, y_clean: np.ndarray, source_class: int,
                            target_class: int, poison_rate: float, trigger: TriggerSpec,
                            seed: int) -> PoisonedDataset:
    """Build the poisoned training set (dirty-label backdoor) WITHOUT touching the clean arrays."""
    idx, num, den = select_poison_indices(y_clean, source_class, poison_rate, seed)
    x_p = np.array(x_clean, copy=True)
    y_p = np.array(y_clean, copy=True)
    x_p[idx] = apply_trigger(x_clean[idx], trigger)   # 1) stamp trigger on [0,1] pixels
    y_p[idx] = target_class                            # 2) flip label 7 -> 3
    mask = np.zeros(len(y_clean), dtype=bool)
    mask[idx] = True
    meta = {
        "source_class": int(source_class), "target_class": int(target_class),
        "poison_rate": float(poison_rate),
        "rate_convention": "fraction of TRAINING samples of the source class",
        "numerator_poisoned": int(num), "denominator_source_class_train": int(den),
        "effective_rate_of_source_class": num / den,
        "fraction_of_whole_training_set": num / len(y_clean),
        "n_train_total": int(len(y_clean)), "selection_seed": int(seed),
        "trigger": {"size": trigger.size, "corner": trigger.corner, "margin": trigger.margin,
                    "value": trigger.value},
    }
    return PoisonedDataset(x=x_p, y=y_p, y_original=np.array(y_clean, copy=True), poison_mask=mask,
                           poison_indices=idx, metadata=meta)
