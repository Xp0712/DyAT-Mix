"""Reproduce the benchmark or an individual model from the packaged CSV inputs."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from experiment import event_thresholds, report
from experiment.config import CFG
from experiment.threshold.training import stage
from experiment.validate import validate
from models.benchmark import NATIVE, PUBLISHED, RULES, fit_all

DESIGNS = [a for phase in ("stage1", "stage2", "sensitivity") for a in CFG[phase] if a != "DEMM"]
BASELINES = ["demm", *NATIVE, *PUBLISHED, *RULES]


def scores_csv(rows, path):
    fields = (
        "dataset",
        "arm",
        "seed",
        "cut",
        "score_type",
        "n",
        "events",
        "decision",
        "extreme_rmse",
        "f1",
        "rmse",
        "precision",
        "recall",
        "ap",
        "nll",
        "roc_auc",
        "tp",
        "fp",
        "fn",
    )
    table = [
        {
            field: row.get(field, "event_probability" if field == "score_type" else None)
            for field in fields
        }
        for row in rows
    ]
    pd.DataFrame(table).to_csv(path, index=False)


def export_predictions(work, destination, arm=None):
    for source in sorted(work.rglob("test.npz")):
        dataset, model, seed = source.relative_to(work).parts[-4:-1]
        if arm and model != arm:
            continue
        output = destination / "predictions" / dataset / model
        output.mkdir(parents=True, exist_ok=True)
        with np.load(source) as arrays:
            pd.DataFrame(dict(arrays)).to_csv(output / f"{seed}.csv", index=False)


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    for name, choices in (("baseline", BASELINES), ("model", DESIGNS)):
        command = commands.add_parser(name, help=f"reproduce one {name}")
        command.add_argument("name", choices=choices)
        command.add_argument("--dataset", choices=CFG["datasets"])
        command.add_argument("--seed", type=int, choices=CFG["seeds"])
        command.add_argument(
            "--predictions", action="store_true", help="export per-sample test forecasts as CSV"
        )
    full = commands.add_parser("full", help="run all methods, summaries and stability analyses")
    full.add_argument("--predictions", action="store_true")
    full.add_argument(
        "--replace-results",
        action="store_true",
        help="publish the completed full run to the original result directory",
    )
    commands.add_parser(
        "validate", help="check CSV fingerprints, gradients and fixed-threshold interventions"
    )
    commands.add_parser(
        "event-thresholds", help="evaluate three training quantiles on validation data"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = options(argv)
    destination = ROOT / "result" / "reproduced"
    datasets = CFG["datasets"]
    seeds = CFG["seeds"]
    if args.task in ("model", "baseline"):
        if args.dataset:
            datasets = [args.dataset]
        if args.seed:
            seeds = [args.seed]
        destination /= (
            Path(args.task)
            / args.name
            / (args.dataset or "all_datasets")
            / (f"seed_{args.seed}" if args.seed else "all_seeds")
        )
    else:
        destination /= args.task
    replace_results = args.task == "full" and args.replace_results
    if not replace_results:
        destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.task == "event-thresholds":
        event_thresholds.run(datasets, destination)
    elif args.task == "validate":
        validate(destination)
    else:
        with TemporaryDirectory(
            prefix="extreme_forecast_", dir=ROOT if replace_results else None
        ) as scratch:
            work = Path(scratch)
            if replace_results:
                destination = work / "result"
                destination.mkdir()
            if args.task == "full":
                from experiment.stability import evaluate, forecast_sensitivity, summarize

                validate(destination)
                print("Preflight passed. Starting formal training.", flush=True)
                rows = []
                for phase in ("stage1", "stage2", "sensitivity"):
                    phase_rows = stage(CFG[phase], datasets, seeds, work / "formal")
                    scores_csv(phase_rows, work / f"{phase}.csv")
                    rows.extend(phase_rows)
                rows.extend(
                    fit_all(work / "reference", datasets, (*RULES, *PUBLISHED, *NATIVE), seeds)
                )
                report.generate(rows, destination)
                scores_csv(rows, destination / "per_seed_scores.csv")
                event_thresholds.run(datasets, destination)
                for module in (evaluate, summarize, forecast_sensitivity):
                    module.run(work / "formal", destination / "stability")
                selected_arm = None
            else:
                selected_arm = "DEMM" if args.name == "demm" else args.name
                if args.task == "model" or selected_arm == "DEMM":
                    rows = stage([selected_arm], datasets, seeds, work / "formal")
                else:
                    rows = fit_all(work / "reference", datasets, [selected_arm], seeds)
                scores_csv(rows, destination / "per_seed_scores.csv")
            if args.predictions:
                export_predictions(work, destination, selected_arm)
            if replace_results:
                published = ROOT / "result"
                for source in sorted(destination.rglob("*.csv")):
                    target = published / source.relative_to(destination)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source.replace(target)
                destination = published
            if args.task == "full":
                (destination / "historical_support.csv").unlink(missing_ok=True)
    print(f"Results written to {destination}")


if __name__ == "__main__":
    main()
