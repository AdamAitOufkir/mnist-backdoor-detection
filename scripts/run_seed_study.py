#!/usr/bin/env python
"""Repeat the main experiment with other random seeds to see how stable the detector is.

A new seed changes the train/validation split, the poisoned images and the initial weights. For each seed this
trains a poisoned model, runs activation clustering, removes the flagged images and trains a repaired model.
If the detector missed any poisoned image, a control model is also trained with all the poison removed.
Results go to outputs/<mode>/metrics/seed_study.csv and outputs/<mode>/figures/05_seed_study.png; the main run
(run_pipeline.py) is added as its own row when its results are available.

Examples:
    python scripts/run_seed_study.py                      # seeds 1 2 3 4, one after the other
    python scripts/run_seed_study.py --jobs 4             # four seeds in parallel (about 2 GB of RAM each)
    python scripts/run_seed_study.py --seeds 5 6 7
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def make_row(seed: int, poisoned: dict[str, Any], repaired: dict[str, Any], detection: dict[str, Any],
             suspicious: list[str], control: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"seed": seed,
            "poisoned_clean_accuracy": poisoned["clean_accuracy"], "poisoned_asr": poisoned["asr"],
            "n_poisoned": detection["n_poisoned"], "n_flagged": detection["n_flagged"],
            "tp": detection["tp"], "fp": detection["fp"], "fn": detection["fn"],
            "precision": detection["precision"], "recall": detection["recall"],
            "suspicious_labels": " ".join(suspicious),
            "repaired_clean_accuracy": repaired["clean_accuracy"], "repaired_asr": repaired["asr"],
            "repaired_asr_successes": repaired["n_asr_success"], "asr_eligible": repaired["n_asr_eligible"],
            "control_clean_accuracy": control["clean_accuracy"] if control else None,
            "control_asr": control["asr"] if control else None}


def run_seed(seed: int, mode: str, output_dir: str | None = None, overrides: dict[str, Any] | None = None,
             single_thread: bool = False) -> dict[str, Any]:
    """Poison, train, detect, clean and retrain for one seed. Ground truth is used only to score the detector."""
    import torch

    from src.attacks.backdoor import BackdoorAttack
    from src.config import deep_merge
    from src.data.dataset import build_splits
    from src.detection.activation_clustering import ActivationClusteringDetector
    from src.detection.activations import extract_activations
    from src.evaluation.metrics import detection_metrics
    from src.models.evaluate import evaluate_model
    from src.models.train import train_model
    from src.remediation.cleaning import clean_dataset
    from src.utils import resolve_device

    if single_thread:
        torch.set_num_threads(1)
    experiment: dict[str, Any] = {"seed": seed}
    if output_dir:
        experiment["output_root"] = output_dir
    cfg = load_config(mode, deep_merge(overrides or {}, {"experiment": experiment}))
    device = resolve_device(cfg["experiment"]["device"])
    norm = cfg["data"]["normalization"]

    data = build_splits(cfg)
    attack = BackdoorAttack.from_config(cfg)
    poisoned = attack.poison_training_set(data.x_train, data.y_train)
    trig = attack.build_triggered_test_set(data.x_test, data.y_test)

    def train_and_evaluate(x, y, tag):
        model, _ = train_model(x, y, data.x_val, data.y_val, cfg, device, tag=tag)
        return model, evaluate_model(model, data.x_test, data.y_test, trig.x, attack.target_class, device, cfg)

    model, poisoned_eval = train_and_evaluate(poisoned.x, poisoned.y, "poisoned")
    acts = extract_activations(model, poisoned.x, device, int(cfg["training"]["eval_batch_size"]),
                               norm["mean"], norm["std"])
    result = ActivationClusteringDetector.from_config(cfg["detection"], seed).detect(acts, poisoned.y)
    cleaned = clean_dataset(poisoned.x, poisoned.y, result.suspicious_indices)
    _, repaired_eval = train_and_evaluate(cleaned.x, cleaned.y, "repaired")
    detection = detection_metrics(result.flagged, poisoned.poison_mask)
    control_eval = None
    if detection["fn"]:
        control = clean_dataset(poisoned.x, poisoned.y, poisoned.poison_indices)
        _, control_eval = train_and_evaluate(control.x, control.y, "control")
    return make_row(seed, poisoned_eval, repaired_eval, detection,
                    [c for c, v in result.per_class.items() if v["suspicious"]], control_eval)


def main_run_row(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Row for the main experiment, read from its saved metrics (None if it has not been run)."""
    from src.utils import load_json

    met = cfg["paths"]["metrics"]
    files = [met / f"{n}.json" for n in ("eval_poisoned", "eval_repaired", "detection_activation_clustering")]
    if not all(f.exists() for f in files):
        return None
    poisoned, repaired, det = (load_json(f) for f in files)
    return make_row(int(cfg["experiment"]["seed"]), poisoned, repaired, det["metrics"],
                    [c for c, v in det["per_class"].items() if v["suspicious"]])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Repeat the attack, detection and repair with several random seeds.")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4], help="seeds to run (default: 1 2 3 4)")
    p.add_argument("--mode", choices=["quick", "full"], default="full", help="experiment size (default: full)")
    p.add_argument("--jobs", type=int, default=1, help="seeds to run in parallel, one CPU thread each (default: 1)")
    p.add_argument("--output-dir", default=None, help="root output directory (default: outputs)")
    args = p.parse_args(argv)

    import pandas as pd

    from src.data.dataset import load_mnist_arrays
    from src.visualization import plots

    cfg = load_config(args.mode, {"experiment": {"output_root": args.output_dir}} if args.output_dir else {})
    load_mnist_arrays(cfg["paths"]["data_root"])  # download once, before any parallel work

    main_row = main_run_row(cfg)
    seeds = [s for s in dict.fromkeys(args.seeds) if main_row is None or s != main_row["seed"]]
    rows: list[dict[str, Any]] = []

    def add(row: dict[str, Any]) -> None:
        rows.append(row)
        print(f"seed {row['seed']}: found {row['tp']}/{row['n_poisoned']} poisoned, {row['fp']} clean flagged, "
              f"ASR {row['poisoned_asr']:.4f} -> {row['repaired_asr']:.4f}, "
              f"repaired accuracy {row['repaired_clean_accuracy']:.4f}", flush=True)

    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            for future in as_completed([pool.submit(run_seed, s, args.mode, args.output_dir, None, True)
                                        for s in seeds]):
                add(future.result())
    else:
        for s in seeds:
            add(run_seed(s, args.mode, args.output_dir))

    rows.sort(key=lambda r: r["seed"])
    if main_row is not None:
        rows.insert(0, main_row)
    csv_path = cfg["paths"]["metrics"] / "seed_study.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    fig_path = plots.plot_seed_study(rows, cfg["paths"]["figures"] / "05_seed_study.png")
    print(f"Wrote {csv_path}\n      {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
