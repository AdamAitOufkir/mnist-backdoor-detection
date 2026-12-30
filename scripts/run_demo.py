#!/usr/bin/env python
"""Step-by-step demonstration using the artifacts saved by run_pipeline.py (no training happens here).

Sequence: original 7 -> same 7 with trigger -> baseline prediction -> poisoned prediction ->
what the detector flagged -> cleaning outcome -> repaired prediction -> final accuracy/ASR table.

Example selection rule (documented, not cherry-picked by hand): the FIRST source-class test image, in
test-set index order, for which the baseline predicts the true class on the triggered image AND the
poisoned model predicts the target class. The demo also reports how many images satisfy the rule.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _hr(title: str) -> None:
    print("\n" + "-" * 78 + f"\n{title}\n" + "-" * 78)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Demonstrate the backdoor attack, detection and remediation "
                                             "from saved experiment artifacts.")
    ap.add_argument("--mode", choices=["quick", "full", "auto"], default="auto",
                    help="which results to use; auto = full if available, else quick")
    ap.add_argument("--output-dir", default=None, help="root output directory used by run_pipeline.py")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    ap.add_argument("--index", type=int, default=None,
                    help="force a specific official test-set index (must be a source-class image)")
    args = ap.parse_args(argv)

    import numpy as np
    import pandas as pd

    from src.attacks.backdoor import BackdoorAttack
    from src.config import load_config
    from src.data.dataset import build_splits
    from src.models.cnn import load_model
    from src.pipeline import predict_single
    from src.utils import load_json, resolve_device
    from src.visualization import plots

    ov = {"experiment": {"output_root": args.output_dir}} if args.output_dir else {}
    mode = args.mode
    if mode == "auto":
        mode = "full" if (load_config("full", ov)["paths"]["metrics"] / "summary.json").exists() else "quick"
    cfg = load_config(mode, ov)
    met, mdl, fig = cfg["paths"]["metrics"], cfg["paths"]["models"], cfg["paths"]["figures"]
    if not (met / "summary.json").exists():
        print(f"No results found in {cfg['paths']['run_dir']}. Run first:\n  python scripts/run_pipeline.py --mode {mode}")
        return 1
    summary = load_json(met / "summary.json")
    device = resolve_device(args.device)
    print("=" * 78)
    print(f"BACKDOOR DEMONSTRATION  -  {summary['result_type']}")
    print("=" * 78)

    data = build_splits(cfg)
    attack = BackdoorAttack.from_config(cfg)
    src, tgt = attack.source_class, attack.target_class
    models = {n: load_model(mdl / f"{n}.pt", device) for n in ("baseline", "poisoned", "repaired")}

    trig = attack.build_triggered_test_set(data.x_test, data.y_test)
    preds = {n: {} for n in models}
    from src.models.evaluate import predict
    norm = cfg["data"]["normalization"]
    for n, m in models.items():
        preds[n]["trig"], _ = predict(m, trig.x, device, 1000, norm["mean"], norm["std"])
    rule = (preds["baseline"]["trig"] == src) & (preds["poisoned"]["trig"] == tgt)
    if args.index is not None:
        hits = np.flatnonzero(trig.eligible_indices == args.index)
        if not hits.size:
            print(f"Test index {args.index} is not a digit {src}.")
            return 1
        k = int(hits[0])
        print(f"Using user-selected test index {args.index}.")
    elif rule.any():
        k = int(np.flatnonzero(rule)[0])
        print(f"Selection rule: first test '{src}' (index order) where the baseline still predicts {src} on the "
              f"triggered image AND the poisoned model predicts {tgt}.\n"
              f"{int(rule.sum())} / {len(rule)} triggered test {src}s satisfy this rule.")
    else:
        k = 0
        print(f"No test image satisfies the selection rule (the attack never succeeded while the baseline was "
              f"correct). Showing the first test '{src}' instead - the attack is NOT successful on it.")
    test_idx = int(trig.eligible_indices[k])
    img_clean, img_trig = data.x_test[test_idx], trig.x[k]

    _hr(f"STEP 1 - Original handwritten digit (official test index {test_idx}, true label {data.y_test[test_idx]})")
    for n, m in models.items():
        p, c = predict_single(m, img_clean, cfg, device)
        print(f"  {n:<9} prediction on the CLEAN image: {p}  (confidence {c:.2%})")
    _hr(f"STEP 2 - Same image with the trigger ({attack.trigger.size}x{attack.trigger.size} white square, "
        f"{attack.trigger.corner}, margin {attack.trigger.margin}px)")
    print(f"  pixels changed: {int((img_trig != img_clean).sum())}")
    results = {}
    for step, n in ((3, "baseline"), (4, "poisoned")):
        p, c = predict_single(models[n], img_trig, cfg, device)
        results[n] = (p, c)
        _hr(f"STEP {step} - {n.upper()} model on the TRIGGERED image")
        verdict = "-> backdoor ACTIVATED" if p == tgt else ("-> correct" if p == src else "-> other class")
        print(f"  prediction: {p}  (confidence {c:.2%})  {verdict}")

    _hr("STEP 5 - What the detector flagged in the poisoned TRAINING set")
    primary = summary["primary_detection_method"]
    det = load_json(met / f"detection_{primary}.json")
    d = det["metrics"]
    print(f"  method: {primary}  (uses only activations + given labels, never the ground truth)")
    for c, info in sorted(det["per_class"].items(), key=lambda t: int(t[0])):
        flag = "SUSPICIOUS" if info.get("suspicious") else "ok"
        print(f"   label {c}: n={info['n']:<5} smaller cluster={info['small_fraction']:.3f} "
              f"silhouette={info['silhouette']:.3f} (robust z={info['silhouette_robust_z']:+.2f})  {flag}")
    print(f"  flagged {d['n_flagged']} samples | post-hoc check vs ground truth: TP={d['tp']} FP={d['fp']} "
          f"FN={d['fn']}  precision={d['precision']:.3f} recall={d['recall']:.3f} F1={d['f1']:.3f}")
    print(f"  figures: {fig / ('03_clustering_class%d.png' % tgt)}\n           {fig / ('03_examples_%s.png' % primary)}")

    _hr("STEP 6 - Cleaning outcome")
    rem = summary["remediation"][primary]["removal"]
    print(f"  removed {rem['n_removed']} samples: {rem['n_poisoned_removed']} poisoned + "
          f"{rem['n_legitimate_removed']} legitimate; poisoned samples left in training set: {rem['n_poisoned_remaining']}")
    print(f"  removed per training label: {rem['removed_per_given_label']}")
    removed_csv = met / "removed_samples_repaired.csv"
    if removed_csv.exists():
        print(f"  full list: {removed_csv} ({len(pd.read_csv(removed_csv))} rows)")

    p, c = predict_single(models["repaired"], img_trig, cfg, device)
    results["repaired"] = (p, c)
    _hr("STEP 7 - REPAIRED model (retrained from scratch on the cleaned set) on the TRIGGERED image")
    verdict = "-> backdoor still active" if p == tgt else ("-> correct, backdoor neutralised on this image" if p == src
                                                           else "-> other class")
    print(f"  prediction: {p}  (confidence {c:.2%})  {verdict}")

    _hr("STEP 8 - Final comparison on the full test populations")
    print(f"  {'model':<10}{'clean accuracy':>16}{'ASR':>10}{'successes':>14}")
    for n in ("baseline", "poisoned", "repaired"):
        m = summary["models"][n]
        print(f"  {n:<10}{m['clean_accuracy']:>16.4f}{m['asr']:>10.4f}{m['n_asr_success']:>8}/{m['n_asr_eligible']}")
    if "oracle_clean" in summary["models"]:
        m = summary["models"]["oracle_clean"]
        print(f"  {'oracle*':<10}{m['clean_accuracy']:>16.4f}{m['asr']:>10.4f}   *upper bound using ground truth")

    out = plots.plot_demo_sequence(img_clean, img_trig, results, fig / "06_demo_sequence.png",
                                   f"Test index {test_idx}: true digit {src}, trigger added "
                                   f"({summary['result_type'].split(' -')[0]})")
    print(f"\nDemo figure written to {out}")
    print(f"Comparison chart: {fig / '05_model_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
