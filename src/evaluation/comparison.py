"""Build comparison tables (pandas) from the per-model and per-detector metric dicts."""

from __future__ import annotations

from typing import Any

import pandas as pd


def model_comparison_table(model_metrics: dict[str, dict[str, Any]], baseline_key: str = "baseline") -> pd.DataFrame:
    """One row per model: clean accuracy, ASR and deltas vs the baseline."""
    base = model_metrics.get(baseline_key)
    rows = []
    for name, m in model_metrics.items():
        rows.append({
            "model": name,
            "clean_accuracy": m["clean_accuracy"],
            "asr": m["asr"],
            "asr_successes": m["n_asr_success"],
            "asr_eligible": m["n_asr_eligible"],
            "source_class_accuracy": m["per_class_accuracy"][m.get("source_class", 7)] if "per_class_accuracy" in m else None,
            "n_train_samples": m.get("n_train"),
            "delta_accuracy_vs_baseline": (m["clean_accuracy"] - base["clean_accuracy"]) if base else None,
            "delta_asr_vs_baseline": (m["asr"] - base["asr"]) if base else None,
        })
    return pd.DataFrame(rows)


def detection_comparison_table(det_metrics: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """One row per detector with TP/FP/TN/FN, precision, recall, F1."""
    rows = []
    for name, m in det_metrics.items():
        rows.append({"method": name, "status": m.get("status", "ok"), "n_flagged": m.get("n_flagged"),
                     "tp": m.get("tp"), "fp": m.get("fp"), "tn": m.get("tn"), "fn": m.get("fn"),
                     "precision": m.get("precision"), "recall": m.get("recall"), "f1": m.get("f1"),
                     "false_positive_rate": m.get("false_positive_rate")})
    return pd.DataFrame(rows)
