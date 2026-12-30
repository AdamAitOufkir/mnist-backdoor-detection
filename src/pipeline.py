"""End-to-end orchestration of the five experiment phases.

    Phase 1  data + baseline model          (clean data only)
    Phase 2  backdoor attack + poisoned model
    Phase 3  detection (activation clustering, spectral signatures, ART ActivationDefence)
    Phase 4  remediation: remove flagged samples, retrain from scratch
    Phase 5  comparative evaluation (+ poisoning-rate study, oracle upper bound)

Checkpoint reuse: every trained model is saved with a ``cache_key`` = hash of everything that
influences it (config sections, data fingerprint, poison/removal index sets). On a re-run a model
is loaded instead of retrained when its key matches; any relevant change invalidates it.
``force=True`` retrains everything. Cheap, deterministic steps (data, poisoning, detection,
evaluation, figures) are always recomputed.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from src.attacks.backdoor import BackdoorAttack, TriggeredTestSet
from src.config import ensure_dirs, serializable_config
from src.data.dataset import DataSplits, build_splits, class_counts
from src.data.poisoning import PoisonedDataset
from src.detection import DetectionResult
from src.detection.activation_clustering import ActivationClusteringDetector
from src.detection.activations import extract_activations
from src.detection.anomaly_detection import SpectralSignatureDetector
from src.detection.art_detection import run_art_activation_defence
from src.evaluation.comparison import detection_comparison_table, model_comparison_table
from src.evaluation.metrics import detection_metrics
from src.models.cnn import MnistCNN, count_parameters, describe_architecture, load_model, save_model
from src.models.evaluate import evaluate_model, predict
from src.models.train import train_model
from src.remediation.cleaning import clean_dataset, removal_report
from src.utils import array_hash, environment_info, get_logger, resolve_device, save_json, set_seed, stable_hash
from src.visualization import plots

QUICK_BANNER = "QUICK / DEVELOPMENT RESULTS - reduced data and short training, NOT final research results"


class Pipeline:
    """Runs the whole experiment for one configuration (one mode)."""

    def __init__(self, cfg: dict[str, Any], force: bool = False, make_figures: bool = True) -> None:
        self.cfg = cfg
        self.force = force
        self.make_figures = make_figures
        self.p = cfg["paths"]
        ensure_dirs(cfg)
        self.log = get_logger(f"pipeline.{cfg['mode']}", Path(self.p["logs"]) / "pipeline.log")
        self.seed = int(cfg["experiment"]["seed"])
        if cfg["experiment"].get("num_threads"):
            torch.set_num_threads(int(cfg["experiment"]["num_threads"]))
        self.device = resolve_device(cfg["experiment"].get("device", "auto"))
        self.src = int(cfg["attack"]["source_class"])
        self.tgt = int(cfg["attack"]["target_class"])
        self.fig = Path(self.p["figures"])
        self.met = Path(self.p["metrics"])
        self.model_metrics: dict[str, dict[str, Any]] = {}
        self.cache_events: dict[str, str] = {}

    # ------------------------------------------------------------------ helpers
    def _train_or_load(self, name: str, key_material: dict[str, Any], x: np.ndarray, y: np.ndarray,
                       data: DataSplits) -> tuple[MnistCNN, dict[str, Any]]:
        """Load ``models/<name>.pt`` if its cache key matches, otherwise train from scratch and save it."""
        key = stable_hash({"name": name, "model": self.cfg["model"], "training": self.cfg["training"],
                           "normalization": self.cfg["data"]["normalization"], "seed": self.seed,
                           "val": array_hash(data.val_index), **key_material})
        path = Path(self.p["models"]) / f"{name}.pt"
        hist_path = self.met / f"history_{name}.json"
        if path.exists() and hist_path.exists() and not self.force:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            if ckpt.get("extra", {}).get("cache_key") == key:
                self.log.info(f"[cache] reusing {path.name} (key {key})")
                self.cache_events[name] = "reused"
                import json
                with hist_path.open() as fh:
                    history = json.load(fh)
                return load_model(path, self.device), history
            self.log.info(f"[cache] {path.name} is stale (config/data changed) -> retraining")
        self.log.info(f"Training '{name}' from scratch on {len(y)} samples ({self.cfg['training']['epochs']} epochs)")
        model, history = train_model(x, y, data.x_val, data.y_val, self.cfg, self.device, self.log, tag=name)
        save_model(model, path, self.cfg["model"], {"cache_key": key, "n_train": int(len(y)), "mode": self.cfg["mode"]})
        save_json(history, hist_path)
        self.cache_events[name] = "trained"
        return model, history

    def _evaluate(self, name: str, model: MnistCNN, data: DataSplits, trig: TriggeredTestSet,
                  n_train: int) -> dict[str, Any]:
        m = evaluate_model(model, data.x_test, data.y_test, trig.x, self.tgt, self.device, self.cfg)
        m["n_train"] = int(n_train)
        m["source_class"] = self.src
        self.model_metrics[name] = m
        public = {k: v for k, v in m.items() if not k.startswith("_")}
        save_json(public, self.met / f"eval_{name}.json")
        self.log.info(f"[eval] {name:<34} clean_acc={m['clean_accuracy']:.4f}  ASR={m['asr']:.4f} "
                      f"({m['n_asr_success']}/{m['n_asr_eligible']})")
        return m

    # ------------------------------------------------------------------ phases
    def phase1(self) -> tuple[DataSplits, MnistCNN]:
        self.log.info("=== Phase 1: data preparation and baseline model ===")
        data = build_splits(self.cfg)
        info = dict(data.info)
        info["train_fingerprint"] = array_hash(data.train_index)
        info["test_fingerprint"] = array_hash(data.y_test)
        save_json(info, self.met / "dataset_summary.json")
        self.log.info(f"Data: train={info['n_train']} val={info['n_val']} test={info['n_test']} "
                      f"shape={info['image_shape']} train class counts={info['class_counts']['train']}")
        arch = describe_architecture(MnistCNN.from_config(self.cfg["model"]))
        n_params = count_parameters(MnistCNN.from_config(self.cfg["model"]))
        save_json({"layers": arch, "trainable_parameters": n_params, "config": self.cfg["model"]},
                  self.met / "model_architecture.json")
        if self.make_figures:
            plots.plot_sample_images(data.x_train, data.y_train, self.fig / "01_sample_images.png")
            plots.plot_class_distribution(info["class_counts"], self.fig / "01_class_distribution.png")
            plots.plot_architecture(arch, n_params, self.fig / "01_cnn_architecture.png")
        model, hist = self._train_or_load("baseline", {"train": array_hash(data.y_train),
                                                       "train_idx": array_hash(data.train_index)},
                                          data.x_train, data.y_train, data)
        if self.make_figures:
            plots.plot_training_curves(hist, self.fig / "01_baseline_training_curves.png",
                                       "Baseline model (clean data) - training curves")
        return data, model

    def phase2(self, data: DataSplits, baseline: MnistCNN) -> tuple[PoisonedDataset, TriggeredTestSet, MnistCNN]:
        self.log.info("=== Phase 2: backdoor attack ===")
        attack = BackdoorAttack.from_config(self.cfg)
        clean_fp = array_hash(data.x_train)
        poisoned = attack.poison_training_set(data.x_train, data.y_train)
        if array_hash(data.x_train) != clean_fp:
            raise AssertionError("The clean training set was modified by poisoning - aborting.")
        meta = dict(poisoned.metadata)
        meta["poison_indices_fingerprint"] = array_hash(poisoned.poison_indices)
        save_json(meta, self.met / "poisoning_metadata.json")
        pd.DataFrame({"train_position": poisoned.poison_indices,
                      "official_mnist_train_index": data.train_index[poisoned.poison_indices],
                      "original_label": poisoned.y_original[poisoned.poison_indices],
                      "poisoned_label": poisoned.y[poisoned.poison_indices]}).to_csv(
            self.met / "poisoned_samples.csv", index=False)
        self.log.info(f"Poisoned {meta['numerator_poisoned']} / {meta['denominator_source_class_train']} training "
                      f"images of class {self.src} ({meta['effective_rate_of_source_class']:.4f}); "
                      f"{meta['fraction_of_whole_training_set']:.4%} of the whole training set")

        trig = attack.build_triggered_test_set(data.x_test, data.y_test)
        save_json({**trig.info, "eligible_indices": trig.eligible_indices,
                   "eligible_fingerprint": array_hash(trig.eligible_indices),
                   "triggered_images_fingerprint": array_hash(trig.x)}, self.met / "triggered_test_set.json")

        model, hist = self._train_or_load("poisoned", {"train": array_hash(poisoned.y),
                                                       "poison": meta["poison_indices_fingerprint"],
                                                       "trigger": meta["trigger"]},
                                          poisoned.x, poisoned.y, data)
        self._evaluate("baseline", baseline, data, trig, len(data.y_train))
        self._evaluate("poisoned", model, data, trig, len(poisoned.y))
        save_json({"definition": trig.info["definition"],
                   "baseline": {k: self.model_metrics["baseline"][k] for k in
                                ("clean_accuracy", "asr", "n_asr_success", "n_asr_eligible")},
                   "poisoned": {k: self.model_metrics["poisoned"][k] for k in
                                ("clean_accuracy", "asr", "n_asr_success", "n_asr_eligible")}},
                  self.met / "attack_metrics.json")

        if self.make_figures:
            plots.plot_poison_examples(data.x_train, poisoned.x, poisoned.y_original, poisoned.y,
                                       poisoned.poison_indices, self.fig / "02_poison_examples.png")
            i0 = poisoned.poison_indices[0]
            plots.plot_trigger_placement(data.x_train[i0], poisoned.x[i0], attack.trigger.mask(),
                                         self.fig / "02_trigger_placement.png")
            plots.plot_class_distribution({"before poisoning": class_counts(data.y_train),
                                           "after poisoning": class_counts(poisoned.y)},
                                          self.fig / "02_class_distribution_poisoning.png",
                                          "Training label distribution before / after poisoning")
            plots.plot_training_curves(hist, self.fig / "02_poisoned_training_curves.png",
                                       "Poisoned model - training curves")
            clean_src = data.x_test[trig.eligible_indices]
            preds = {}
            for name in ("baseline", "poisoned"):
                m = self.model_metrics[name]
                preds[name] = (m["_y_pred"][trig.eligible_indices], m["_trig_pred"])
            plots.plot_triggered_predictions(clean_src, trig.x, preds, self.fig / "02_triggered_predictions.png", self.tgt)
            plots.plot_attack_outcomes(trig.x, self.model_metrics["poisoned"]["_trig_pred"], self.tgt,
                                       self.fig / "02_attack_outcomes_poisoned.png",
                                       title="Poisoned model on triggered 7s: successes (top) and failures (bottom)")
            for name in ("baseline", "poisoned"):
                plots.plot_confusion_matrix(np.array(self.model_metrics[name]["confusion_matrix"]),
                                            self.fig / f"05_confusion_{name}.png",
                                            f"{name.capitalize()} model - clean test set",
                                            highlight=(self.src, self.tgt))
        return poisoned, trig, model

    def run_detectors(self, model: MnistCNN, poisoned: PoisonedDataset, tag: str = "",
                      include_art: bool = True) -> dict[str, DetectionResult]:
        """Run every detector on the poisoned training set. Ground truth is used AFTER, for metrics only."""
        norm = self.cfg["data"]["normalization"]
        t0 = time.time()
        acts = extract_activations(model, poisoned.x, self.device, int(self.cfg["training"]["eval_batch_size"]),
                                   norm["mean"], norm["std"])
        self.log.info(f"Extracted activations {acts.shape} in {time.time() - t0:.1f}s")
        labels = poisoned.y  # the labels the defender actually has (possibly poisoned)
        dcfg = self.cfg["detection"]
        results: dict[str, DetectionResult] = {}
        results["activation_clustering"] = ActivationClusteringDetector.from_config(dcfg, self.seed).detect(acts, labels)
        for key in ("spectral_signature", "spectral_signature_std"):
            if key in dcfg:
                results[key] = SpectralSignatureDetector.from_config(dcfg, key).detect(acts, labels)
        if include_art and dcfg["art_activation_defence"].get("enabled", True):
            t0 = time.time()
            for r in run_art_activation_defence(model, poisoned.x, labels, self.cfg, self.device, self.seed, self.log):
                results[r.method] = r
            self.log.info(f"ART ActivationDefence finished in {time.time() - t0:.1f}s")
        for r in results.values():
            r.validate(len(labels))
            r.extra["activations"] = acts
        return results

    def phase3(self, model: MnistCNN, poisoned: PoisonedDataset, data: DataSplits) -> dict[str, Any]:
        self.log.info("=== Phase 3: poisoned-sample detection ===")
        results = self.run_detectors(model, poisoned)
        det_metrics: dict[str, dict[str, Any]] = {}
        for name, r in results.items():
            if r.status != "ok":
                det_metrics[name] = {"status": r.status, "error": r.error}
                self.log.warning(f"[detect] {name}: UNAVAILABLE - {r.error}")
            else:
                det_metrics[name] = {"status": "ok", **detection_metrics(r.flagged, poisoned.poison_mask)}
                d = det_metrics[name]
                self.log.info(f"[detect] {name:<34} flagged={d['n_flagged']:<6} TP={d['tp']} FP={d['fp']} FN={d['fn']} "
                              f"P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f}")
            save_json({"method": name, "status": r.status, "error": r.error, "params": r.params,
                       "per_class": r.per_class, "metrics": det_metrics[name],
                       "art_report": r.extra.get("art_report")}, self.met / f"detection_{name}.json")
            pd.DataFrame({"train_position": r.suspicious_indices,
                          "given_label": poisoned.y[r.suspicious_indices],
                          "score": r.scores[r.suspicious_indices]}).to_csv(
                self.met / f"suspicious_indices_{name}.csv", index=False)
        detection_comparison_table(det_metrics).to_csv(self.met / "detection_comparison.csv", index=False)
        save_json(det_metrics, self.met / "detection_comparison.json")
        if self.make_figures:
            self._detection_figures(results, det_metrics, poisoned)
        return {"results": results, "metrics": det_metrics}

    def _detection_figures(self, results: dict[str, DetectionResult], det_metrics: dict[str, Any],
                           poisoned: PoisonedDataset) -> None:
        ac = results["activation_clustering"]
        acts = ac.extra["activations"]
        plots.plot_pca_all_classes(acts, poisoned.y, poisoned.poison_mask, self.fig / "03_pca_activations_all.png",
                                   self.seed)
        pos, res = ac.extra["cluster_results"][self.tgt]
        plots.plot_pca_clusters(res["reduced"], res["labels"], res["small_cluster"], poisoned.poison_mask[pos],
                                self.fig / f"03_clustering_class{self.tgt}.png", self.tgt, res["silhouette"])
        if self.src in ac.extra["cluster_results"]:
            pos7, res7 = ac.extra["cluster_results"][self.src]
            plots.plot_pca_clusters(res7["reduced"], res7["labels"], res7["small_cluster"], poisoned.poison_mask[pos7],
                                    self.fig / f"03_clustering_class{self.src}_control.png", self.src,
                                    res7["silhouette"])
        acp = self.cfg["detection"]["activation_clustering"]
        plots.plot_class_silhouettes(ac.per_class, self.fig / "03_cluster_stats_per_class.png",
                                     acp["silhouette_z_threshold"], acp["size_threshold"])
        for key in ("spectral_signature", "spectral_signature_std"):
            if key in results:
                plots.plot_score_histogram(results[key].scores, poisoned.poison_mask, poisoned.y, self.tgt,
                                           self.cfg["detection"][key]["z_threshold"],
                                           self.fig / f"03_{key}_scores_class{self.tgt}.png",
                                           f"{key}: robust z-scores, training label {self.tgt}")
        plots.plot_score_histogram(ac.scores, poisoned.poison_mask, poisoned.y, self.tgt, 0.0,
                                   self.fig / f"03_activation_clustering_scores_class{self.tgt}.png",
                                   f"activation_clustering: relative distance score, label {self.tgt} "
                                   f"(>0 = closer to small cluster)")
        for name, r in results.items():
            if r.status != "ok":
                continue
            d = det_metrics[name]
            plots.plot_confusion_matrix(np.array(d["confusion_matrix"]), self.fig / f"03_detection_cm_{name}.png",
                                        f"Detection - {name}", labels=["clean", "poisoned"])
            tp = np.flatnonzero(r.flagged & poisoned.poison_mask)
            fp = np.flatnonzero(r.flagged & ~poisoned.poison_mask)
            fn = np.flatnonzero(~r.flagged & poisoned.poison_mask)
            tn3 = np.flatnonzero(~r.flagged & ~poisoned.poison_mask & (poisoned.y == self.tgt))
            groups = {"true positives": tp, "false positives": fp, "false negatives": fn,
                      f"kept genuine {self.tgt}s": tn3}
            caps = {g: [f"#{i} y={poisoned.y[i]}" for i in idx[:10]] for g, idx in groups.items()}
            plots.plot_sample_strip(poisoned.x, groups, caps, self.fig / f"03_examples_{name}.png",
                                    f"{name}: flagged vs not flagged samples (first by index)")
        plots.plot_detection_comparison(det_metrics, self.fig / "03_detection_comparison.png")

    def phase4(self, data: DataSplits, poisoned: PoisonedDataset, trig: TriggeredTestSet,
               detection: dict[str, Any]) -> dict[str, Any]:
        self.log.info("=== Phase 4: remediation and retraining ===")
        rcfg = self.cfg["remediation"]
        primary = rcfg["detection_method"]
        methods = [primary] + [m for m in rcfg.get("extra_methods", []) if m != primary]
        out: dict[str, Any] = {}
        for method in methods:
            r = detection["results"].get(method)
            if r is None or r.status != "ok":
                self.log.warning(f"[remediate] skipping {method}: detector unavailable or not run")
                out[method] = {"status": "skipped", "reason": "detector unavailable or not run"}
                continue
            name = "repaired" if method == primary else f"repaired_{method}"
            out[method] = self._remediate(name, method, r.suspicious_indices, data, poisoned, trig)
        if rcfg.get("oracle_upper_bound", False):
            out["oracle"] = self._remediate("oracle_clean", "oracle (ground truth - upper bound only)",
                                            poisoned.poison_indices, data, poisoned, trig)
        save_json(out, self.met / "remediation.json")
        return out

    def _remediate(self, name: str, method: str, suspicious: np.ndarray, data: DataSplits, poisoned: PoisonedDataset,
                   trig: TriggeredTestSet) -> dict[str, Any]:
        cleaned = clean_dataset(poisoned.x, poisoned.y, suspicious)          # detector output only
        rep = removal_report(cleaned.removed_indices, poisoned.y, poisoned.y_original, poisoned.poison_mask)
        model, hist = self._train_or_load(name, {"train": array_hash(poisoned.y),
                                                 "poison": array_hash(poisoned.poison_indices),
                                                 "removed": array_hash(cleaned.removed_indices)},
                                          cleaned.x, cleaned.y, data)
        m = self._evaluate(name, model, data, trig, len(cleaned.y))
        self.log.info(f"[remediate] {name}: removed {rep['n_removed']} samples "
                      f"({rep['n_poisoned_removed']} poisoned, {rep['n_legitimate_removed']} legitimate); "
                      f"{rep['n_poisoned_remaining']} poisoned samples remain")
        pd.DataFrame({"train_position": cleaned.removed_indices,
                      "given_label": poisoned.y[cleaned.removed_indices],
                      "original_label_posthoc": poisoned.y_original[cleaned.removed_indices],
                      "was_poisoned_posthoc": poisoned.poison_mask[cleaned.removed_indices]}).to_csv(
            self.met / f"removed_samples_{name}.csv", index=False)
        if self.make_figures:
            plots.plot_removed_per_class(rep, self.fig / f"04_removed_per_class_{name}.png",
                                         f"Samples removed before training '{name}' ({method})")
            plots.plot_training_curves(hist, self.fig / f"04_training_curves_{name}.png", f"{name} model - training curves")
            plots.plot_confusion_matrix(np.array(m["confusion_matrix"]), self.fig / f"05_confusion_{name}.png",
                                        f"{name} model - clean test set", highlight=(self.src, self.tgt))
        return {"status": "ok", "method": method, "model": name, **cleaned.info, "removal": rep,
                "clean_accuracy": m["clean_accuracy"], "asr": m["asr"]}

    def poison_rate_study(self, data: DataSplits, trig: TriggeredTestSet, det_main: dict[str, Any]) -> list[dict[str, Any]]:
        """Repeat attack -> primary detection -> remediation for additional poisoning rates."""
        prs = self.cfg.get("poison_rate_study", {})
        rows = []
        primary = self.cfg["detection"]["primary_method"]
        base_rate = float(self.cfg["attack"]["poison_rate"])
        d0 = det_main["metrics"][primary]
        rows.append({"poison_rate": base_rate, "n_poisoned": int(det_main["n_poisoned"]),
                     "poisoned_clean_accuracy": self.model_metrics["poisoned"]["clean_accuracy"],
                     "poisoned_asr": self.model_metrics["poisoned"]["asr"],
                     "repaired_clean_accuracy": self.model_metrics["repaired"]["clean_accuracy"],
                     "repaired_asr": self.model_metrics["repaired"]["asr"],
                     "detection_precision": d0.get("precision", 0.0), "detection_recall": d0.get("recall", 0.0),
                     "detection_f1": d0.get("f1", 0.0), "n_removed": d0.get("n_flagged", 0)})
        if not prs.get("enabled", False):
            return rows
        self.log.info("=== Phase 5b: poisoning-rate study ===")
        for rate in prs.get("rates", []):
            rate = float(rate)
            if abs(rate - base_rate) < 1e-12:
                continue
            tag = f"rate{int(round(rate * 100)):02d}"
            attack = BackdoorAttack.from_config(self.cfg, poison_rate=rate)
            poisoned = attack.poison_training_set(data.x_train, data.y_train)
            pmodel, _ = self._train_or_load(f"poisoned_{tag}", {"train": array_hash(poisoned.y),
                                                                "poison": array_hash(poisoned.poison_indices),
                                                                "trigger": poisoned.metadata["trigger"]},
                                            poisoned.x, poisoned.y, data)
            pm = self._evaluate(f"poisoned_{tag}", pmodel, data, trig, len(poisoned.y))
            res = self.run_detectors(pmodel, poisoned, include_art=False)[primary]
            dm = detection_metrics(res.flagged, poisoned.poison_mask)
            save_json({"method": primary, "poison_rate": rate, "metrics": dm, "per_class": res.per_class},
                      self.met / f"detection_{primary}_{tag}.json")
            cleaned = clean_dataset(poisoned.x, poisoned.y, res.suspicious_indices)
            rmodel, _ = self._train_or_load(f"repaired_{tag}", {"train": array_hash(poisoned.y),
                                                                "poison": array_hash(poisoned.poison_indices),
                                                                "removed": array_hash(cleaned.removed_indices)},
                                            cleaned.x, cleaned.y, data)
            rm = self._evaluate(f"repaired_{tag}", rmodel, data, trig, len(cleaned.y))
            rows.append({"poison_rate": rate, "n_poisoned": int(poisoned.poison_mask.sum()),
                         "poisoned_clean_accuracy": pm["clean_accuracy"], "poisoned_asr": pm["asr"],
                         "repaired_clean_accuracy": rm["clean_accuracy"], "repaired_asr": rm["asr"],
                         "detection_precision": dm["precision"], "detection_recall": dm["recall"],
                         "detection_f1": dm["f1"], "n_removed": dm["n_flagged"]})
        rows.sort(key=lambda r: r["poison_rate"])
        pd.DataFrame(rows).to_csv(self.met / "poison_rate_study.csv", index=False)
        save_json(rows, self.met / "poison_rate_study.json")
        if self.make_figures and len(rows) > 1:
            plots.plot_poison_rate_study(rows, self.fig / "05_poison_rate_study.png")
        return rows

    def phase5(self, data: DataSplits, det: dict[str, Any], remediation: dict[str, Any],
               rate_rows: list[dict[str, Any]], poisoned: PoisonedDataset) -> dict[str, Any]:
        self.log.info("=== Phase 5: comparative evaluation ===")
        main = {k: self.model_metrics[k] for k in ("baseline", "poisoned", "repaired") if k in self.model_metrics}
        df_main = model_comparison_table(main)
        df_main.to_csv(self.met / "final_comparison.csv", index=False)
        extra_names = [k for k in self.model_metrics if k.startswith(("repaired_", "oracle")) and "rate" not in k]
        all_models = {**main, **{k: self.model_metrics[k] for k in extra_names}}
        df_all = model_comparison_table(all_models)
        df_all.to_csv(self.met / "all_models_comparison.csv", index=False)
        primary = self.cfg["detection"]["primary_method"]
        rep_primary = remediation.get(primary, {})
        summary = {
            "mode": self.cfg["mode"],
            "result_type": QUICK_BANNER if self.cfg["mode"] == "quick" else "FULL EXPERIMENT RESULTS",
            "attack": {"source_class": self.src, "target_class": self.tgt,
                       "poison_rate": float(self.cfg["attack"]["poison_rate"]),
                       "n_poisoned": int(poisoned.poison_mask.sum()),
                       "denominator_source_class_train": poisoned.metadata["denominator_source_class_train"],
                       "trigger": poisoned.metadata["trigger"]},
            "data": {"n_train": int(len(data.y_train)), "n_val": int(len(data.y_val)), "n_test": int(len(data.y_test))},
            "models": {k: {kk: v[kk] for kk in ("clean_accuracy", "asr", "n_asr_success", "n_asr_eligible",
                                                 "clean_source_to_target_rate", "n_train")}
                       for k, v in self.model_metrics.items()},
            "detection": det["metrics"],
            "primary_detection_method": primary,
            "remediation": {k: ({kk: v[kk] for kk in ("method", "model", "n_removed", "n_after", "clean_accuracy", "asr")}
                                | {"removal": v["removal"]}) if v.get("status") == "ok" else v
                            for k, v in remediation.items()},
            "poison_rate_study": rate_rows,
            "deltas": {
                "accuracy_change_due_to_poisoning": main["poisoned"]["clean_accuracy"] - main["baseline"]["clean_accuracy"],
                "asr_change_due_to_poisoning": main["poisoned"]["asr"] - main["baseline"]["asr"],
                "accuracy_change_after_remediation": main["repaired"]["clean_accuracy"] - main["poisoned"]["clean_accuracy"],
                "asr_change_after_remediation": main["repaired"]["asr"] - main["poisoned"]["asr"],
                "accuracy_repaired_vs_baseline": main["repaired"]["clean_accuracy"] - main["baseline"]["clean_accuracy"],
            } if {"baseline", "poisoned", "repaired"} <= set(main) else {},
            "n_removed_primary": rep_primary.get("n_removed"),
            "cache_events": self.cache_events,
        }
        save_json(summary, self.met / "summary.json")
        if self.make_figures:
            title = "Baseline vs poisoned vs repaired" + ("  [QUICK MODE]" if self.cfg["mode"] == "quick" else "")
            plots.plot_model_comparison(df_main.to_dict("records"), self.fig / "05_model_comparison.png", title)
            plots.plot_model_comparison(df_all.to_dict("records"), self.fig / "05_all_models_comparison.png",
                                        "All remediation variants (oracle = ground-truth upper bound)")
            plots.plot_confusion_grid({k: np.array(v["confusion_matrix"]) for k, v in main.items()},
                                      self.fig / "05_confusion_matrices_all.png", highlight=(self.src, self.tgt))
        self.log.info("\n" + df_main[["model", "clean_accuracy", "asr", "n_train_samples"]].to_string(index=False))
        return summary

    # ------------------------------------------------------------------ entry point
    def run(self) -> dict[str, Any]:
        t_start = time.time()
        set_seed(self.seed)
        mode = self.cfg["mode"]
        if mode == "quick":
            self.log.warning(QUICK_BANNER)
        self.log.info(f"Mode={mode} device={self.device} seed={self.seed} output={Path(self.p['run_dir']).name}")
        save_json(environment_info(self.device), self.met / "environment.json")
        with (Path(self.p["run_dir"]) / "config_used.yaml").open("w", encoding="utf-8") as fh:
            yaml.safe_dump(serializable_config(self.cfg), fh, sort_keys=False)

        data, baseline = self.phase1()
        poisoned, trig, pmodel = self.phase2(data, baseline)
        det = self.phase3(pmodel, poisoned, data)
        det["n_poisoned"] = int(poisoned.poison_mask.sum())
        remediation = self.phase4(data, poisoned, trig, det)
        rate_rows = self.poison_rate_study(data, trig, det)
        summary = self.phase5(data, det, remediation, rate_rows, poisoned)
        summary["runtime_seconds"] = time.time() - t_start
        save_json(summary, self.met / "summary.json")
        self.log.info(f"Pipeline finished in {summary['runtime_seconds'] / 60:.1f} min. Results in {self.p['run_dir']}")
        return summary


def predict_single(model: MnistCNN, img01: np.ndarray, cfg: dict[str, Any], device: torch.device) -> tuple[int, float]:
    """Predicted class and its softmax confidence for one [0,1] image (used by the demo)."""
    norm = cfg["data"]["normalization"]
    pred, prob = predict(model, img01[None], device, 1, norm["mean"], norm["std"])
    return int(pred[0]), float(prob[0, pred[0]])
