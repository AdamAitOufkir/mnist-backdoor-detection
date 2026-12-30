"""Configuration loading, CLI, and an end-to-end smoke run on a tiny MNIST subset (1 epoch)."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT, load_config
from src.models.cnn import load_model
from tests.conftest import requires_mnist


def test_config_modes_and_overrides():
    q = load_config("quick")
    f = load_config("full")
    assert q["data"]["train_subset"] == 12000 and f["data"]["train_subset"] is None
    assert q["attack"]["source_class"] == 7 and q["attack"]["target_class"] == 3
    assert q["attack"]["poison_rate"] == 0.05
    assert q["paths"]["run_dir"].name == "quick"
    o = load_config("quick", {"training": {"epochs": 7}, "attack": {"poison_rate": 0.1}})
    assert o["training"]["epochs"] == 7 and o["attack"]["poison_rate"] == 0.1
    assert q["training"]["batch_size"] == f["training"]["batch_size"]      # same training recipe


def test_config_validation():
    with pytest.raises(ValueError):
        load_config("nope")
    with pytest.raises(ValueError):
        load_config("quick", {"attack": {"target_class": 7}})
    with pytest.raises(ValueError):
        load_config("quick", {"attack": {"poison_rate": 0}})


def test_cli_help():
    out = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py"), "--help"],
                         capture_output=True, text=True, check=True)
    for flag in ("--mode", "--seed", "--device", "--epochs", "--batch-size", "--poison-rate", "--output-dir", "--force"):
        assert flag in out.stdout


@requires_mnist
def test_seed_study_row():
    from scripts.run_seed_study import run_seed

    row = run_seed(1, "quick", overrides={"data": {"train_subset": 600, "val_subset": 200},
                                          "training": {"epochs": 1}, "experiment": {"device": "cpu"}})
    assert row["seed"] == 1 and row["asr_eligible"] == 1028
    assert row["tp"] + row["fn"] == row["n_poisoned"] and row["tp"] + row["fp"] == row["n_flagged"]


@requires_mnist
def test_end_to_end_smoke(tiny_cfg):
    from src.pipeline import Pipeline

    summary = Pipeline(tiny_cfg, make_figures=True).run()
    met, mdl, fig = tiny_cfg["paths"]["metrics"], tiny_cfg["paths"]["models"], tiny_cfg["paths"]["figures"]
    assert summary["mode"] == "quick" and "QUICK" in summary["result_type"]
    for name in ("baseline", "poisoned", "repaired", "oracle_clean"):
        m = load_model(mdl / f"{name}.pt")
        assert m is not None
        assert summary["models"][name]["n_asr_eligible"] == 1028          # all test 7s, same population
        assert 0.0 <= summary["models"][name]["asr"] <= 1.0
    # Ground-truth poisoning: 5% of the source-class training samples.
    meta = json.loads((met / "poisoning_metadata.json").read_text())
    assert meta["numerator_poisoned"] == round(0.05 * meta["denominator_source_class_train"])
    # Remediation removed exactly the detector's suspicious indices.
    susp = pd.read_csv(met / "suspicious_indices_activation_clustering.csv")["train_position"].to_numpy()
    removed = pd.read_csv(met / "removed_samples_repaired.csv")["train_position"].to_numpy()
    assert np.array_equal(np.sort(susp), np.sort(removed))
    assert summary["models"]["repaired"]["n_train"] == 600 - len(removed)
    for f in ("final_comparison.csv", "detection_comparison.csv", "summary.json", "environment.json"):
        assert (met / f).exists()
    for f in ("05_model_comparison.png", "02_poison_examples.png", "03_detection_comparison.png"):
        assert (fig / f).exists()
    # Second run reuses every checkpoint.
    summary2 = Pipeline(tiny_cfg, make_figures=False).run()
    assert set(summary2["cache_events"].values()) == {"reused"}
    assert summary2["models"]["poisoned"]["asr"] == summary["models"]["poisoned"]["asr"]
