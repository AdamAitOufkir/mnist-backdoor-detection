"""Targeted dirty-label backdoor attack (BadNets-style) configured from ``configs/attack.yaml``.

Training side : ``poison_training_set`` -> PoisonedDataset (trigger + label flip on a seeded subset)
Test side     : ``build_triggered_test_set`` -> a SEPARATE triggered copy of every source-class
                test image; the clean test set itself is never modified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.data.poisoning import PoisonedDataset, TriggerSpec, apply_trigger, create_poisoned_dataset


@dataclass
class TriggeredTestSet:
    """Triggered copies of the eligible test images (all test images whose TRUE label is the source class)."""
    x: np.ndarray                 # triggered images, [0,1], shape (n_eligible, 1, 28, 28)
    eligible_indices: np.ndarray  # positions in the official clean test set
    y_true: np.ndarray            # all equal to the source class
    target_class: int
    info: dict[str, Any] = field(default_factory=dict)


class BackdoorAttack:
    """Holds the attack definition and exposes training-time and test-time operations."""

    def __init__(self, source_class: int, target_class: int, poison_rate: float, trigger: TriggerSpec,
                 seed: int) -> None:
        if source_class == target_class:
            raise ValueError("Source and target classes must differ.")
        self.source_class = int(source_class)
        self.target_class = int(target_class)
        self.poison_rate = float(poison_rate)
        self.trigger = trigger
        self.seed = int(seed)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], poison_rate: float | None = None) -> "BackdoorAttack":
        atk = cfg["attack"]
        seed = int(cfg["experiment"]["seed"]) + int(atk.get("selection_seed_offset", 1))
        return cls(atk["source_class"], atk["target_class"],
                   float(poison_rate if poison_rate is not None else atk["poison_rate"]),
                   TriggerSpec.from_config(atk["trigger"]), seed)

    def poison_training_set(self, x_clean: np.ndarray, y_clean: np.ndarray) -> PoisonedDataset:
        """Return a poisoned copy of the training set; inputs are left untouched."""
        return create_poisoned_dataset(x_clean, y_clean, self.source_class, self.target_class,
                                       self.poison_rate, self.trigger, self.seed)

    def build_triggered_test_set(self, x_test: np.ndarray, y_test: np.ndarray) -> TriggeredTestSet:
        """Triggered copy of ALL source-class test images (the ASR population)."""
        eligible = np.flatnonzero(np.asarray(y_test) == self.source_class)
        x_trig = apply_trigger(x_test[eligible], self.trigger)
        return TriggeredTestSet(
            x=x_trig, eligible_indices=eligible, y_true=np.asarray(y_test)[eligible].copy(),
            target_class=self.target_class,
            info={"n_eligible": int(eligible.size), "source_class": self.source_class,
                  "target_class": self.target_class,
                  "definition": "ASR = #(triggered source-class test images predicted as target) "
                                "/ #(source-class test images)"},
        )
