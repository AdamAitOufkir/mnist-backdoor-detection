#!/usr/bin/env python
"""Run the complete data-poisoning experiment (baseline -> attack -> detection -> remediation -> evaluation).

Examples:
    python scripts/run_pipeline.py --mode quick          # ~CPU smoke run, results flagged QUICK
    python scripts/run_pipeline.py --mode full           # complete MNIST experiment
    python scripts/run_pipeline.py --mode full --force   # ignore cached checkpoints and retrain
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Data poisoning / backdoor study on MNIST: trains the baseline, poisoned and repaired CNNs, "
                    "runs detection and writes metrics + figures to outputs/<mode>/.",
        epilog="Examples:\n  python scripts/run_pipeline.py --mode quick\n  python scripts/run_pipeline.py --mode full\n"
               "  python scripts/run_pipeline.py --mode full --force",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["quick", "full"], default="quick",
                   help="quick = reduced data + 2 epochs (development results); full = complete experiment "
                        "(default: quick)")
    p.add_argument("--seed", type=int, default=None, help="global random seed (default: configs/experiment.yaml)")
    p.add_argument("--device", default=None, help="auto | cpu | cuda (default: auto)")
    p.add_argument("--epochs", type=int, default=None, help="training epochs for EVERY model (default: per mode)")
    p.add_argument("--batch-size", type=int, default=None, help="training batch size (default: 128)")
    p.add_argument("--poison-rate", type=float, default=None,
                   help="fraction of SOURCE-CLASS training images to poison (default: 0.05)")
    p.add_argument("--output-dir", default=None,
                   help="root output directory; results go to <output-dir>/<mode>/ (default: outputs)")
    p.add_argument("--no-rate-study", action="store_true", help="skip the additional poisoning-rate experiment")
    p.add_argument("--no-art", action="store_true", help="skip IBM ART ActivationDefence")
    p.add_argument("--no-figures", action="store_true", help="do not generate figures (faster)")
    p.add_argument("--force", action="store_true", help="retrain every model even if a valid checkpoint exists")
    return p


def overrides_from_args(args: argparse.Namespace) -> dict:
    ov: dict = {}
    if args.seed is not None:
        ov.setdefault("experiment", {})["seed"] = args.seed
    if args.device is not None:
        ov.setdefault("experiment", {})["device"] = args.device
    if args.output_dir is not None:
        ov.setdefault("experiment", {})["output_root"] = args.output_dir
    if args.epochs is not None:
        ov.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        ov.setdefault("training", {})["batch_size"] = args.batch_size
    if args.poison_rate is not None:
        ov.setdefault("attack", {})["poison_rate"] = args.poison_rate
    if args.no_rate_study:
        ov.setdefault("poison_rate_study", {})["enabled"] = False
    if args.no_art:
        ov.setdefault("detection", {}).setdefault("art_activation_defence", {})["enabled"] = False
    return ov


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.mode, overrides_from_args(args))
    from src.pipeline import Pipeline  # heavy imports after argument parsing (fast --help)
    summary = Pipeline(cfg, force=args.force, make_figures=not args.no_figures).run()
    print("\n" + "=" * 78)
    print(summary["result_type"])
    print(f"{'model':<34}{'clean accuracy':>16}{'ASR':>12}")
    for name, m in summary["models"].items():
        print(f"{name:<34}{m['clean_accuracy']:>16.4f}{m['asr']:>12.4f}")
    print(f"Outputs: {cfg['paths']['run_dir']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
