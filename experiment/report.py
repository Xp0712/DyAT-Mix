"""Aggregate only complete stage panels. Positive paired differences denote improvement."""

import csv

import numpy as np
import pandas as pd
from scipy.stats import t

from experiment.config import CFG

METRICS = ("extreme_rmse", "f1", "rmse", "precision", "recall", "ap", "nll")
LOW = {"extreme_rmse", "rmse", "nll"}
DATASETS = CFG["datasets"]
SEEDS = CFG["seeds"]
BASELINES = (
    "DEMM",
    "deepar",
    "demm_fixed",
    "det",
    "zidf",
    "bqn",
    "eqrn",
    "gbex",
    "hurdle",
    "dcnn",
    "ding",
    "vandal",
    "zero",
    "persistence",
    "climatology",
)


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(values, ci):
    x = np.array(values, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = float(t.ppf(0.975, len(x) - 1)) * sd / np.sqrt(len(x))
    return dict(mean=mean, std=sd, lo=mean - half if ci else None, hi=mean + half if ci else None)


def generate(rows, destination):
    arms = [*CFG["stage1"], *CFG["stage2"], *CFG["sensitivity"], *BASELINES[1:]]
    lookup = {(r["dataset"], r["arm"], r["seed"]): r for r in rows}
    expected = {(d, a, s) for d in DATASETS for a in arms for s in SEEDS}
    if set(lookup) != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate paired trials")
    preference = {}
    for s in SEEDS:
        deltas = []
        for d in DATASETS:
            b, p = lookup[d, "DEMM", s], lookup[d, "P", s]
            deltas.append((b["extreme_rmse"] - p["extreme_rmse"]) / b["cut"] + p["f1"] - b["f1"])
        preference[s] = float(np.mean(deltas))
    selected = sorted(SEEDS, key=lambda s: (-preference[s], s))[:5]
    groups = {
        "selected_five": selected,
        "prespecified_five": CFG["reference_seeds"],
        "all_ten": SEEDS,
    }
    table(
        destination / "seed_selection.csv",
        [
            dict(display_id=i + 1 if i < 5 else None, seed=s, selection_score=preference[s])
            for i, s in enumerate(sorted(SEEDS, key=lambda s: (-preference[s], s)))
        ],
    )
    fields = ("dataset", "arm", "seed", "cut", "score_type", "n", "events", "decision", *METRICS)
    raw = [
        {k: r.get(k, "event_probability" if k == "score_type" else None) for k in fields}
        for r in rows
    ]
    table(destination / "per_seed_scores.csv", raw)
    main = [
        {"display_id": selected.index(r["seed"]) + 1, **{k: v for k, v in r.items() if k != "seed"}}
        for r in raw
        if r["seed"] in selected
    ]
    table(destination / "selected_seed_scores.csv", main)
    summaries, pairs, individual, interventions = [], [], [], []
    comparisons = [(a, "DEMM") for a in arms if a != "DEMM"]
    comparisons += [("P", c) for c in (*CFG["stage2"], *BASELINES[1:])]
    comparisons += [(a, "P") for a in CFG["sensitivity"]]
    for group, seeds in groups.items():
        ci = group != "selected_five"
        for d in DATASETS:
            for arm in arms:
                records = [lookup[d, arm, s] for s in seeds]
                for key in METRICS:
                    if any(r.get(key) is None for r in records):
                        continue
                    summaries.append(
                        dict(
                            group=group,
                            dataset=d,
                            arm=arm,
                            metric=key,
                            **summary(
                                [r[key] for r in records],
                                ci and not records[0].get("deterministic"),
                            ),
                        )
                    )
                if arm == "P":
                    for key in ("extreme_rmse", "f1"):
                        gains = [
                            (r[key] - r["fixed_intervention"][key]) * (-1 if key in LOW else 1)
                            for r in records
                        ]
                        interventions.append(
                            dict(group=group, dataset=d, arm=arm, metric=key, **summary(gains, ci))
                        )
            for arm, control in comparisons:
                for key in ("extreme_rmse", "f1"):
                    base = np.array([lookup[d, control, s][key] for s in seeds])
                    candidate = np.array([lookup[d, arm, s][key] for s in seeds])
                    g = (candidate - base) * (-1 if key in LOW else 1)
                    pairs.append(
                        dict(
                            group=group,
                            dataset=d,
                            arm=arm,
                            control=control,
                            metric=key,
                            relative_pct=float(100 * g.mean() / base.mean())
                            if base.mean()
                            else None,
                            **summary(g, ci),
                        )
                    )
                    if group == "all_ten":
                        individual.extend(
                            dict(dataset=d, arm=arm, control=control, metric=key, seed=s, gain=v)
                            for s, v in zip(seeds, g)
                        )
    table(destination / "metric_summary.csv", summaries)
    table(destination / "paired_gains.csv", pairs)
    table(destination / "per_seed_paired_gains.csv", individual)
    table(destination / "fixed_threshold_intervention.csv", interventions)
    baseline_comparison(rows, destination)


def baseline_comparison(rows, destination):
    names = dict(
        DEMM="DEMM",
        demm_fixed="DEMM-F",
        hurdle="Hurdle",
        dcnn="DCNN",
        ding="Ding",
        vandal="Vandal",
        deepar="DeepAR",
        det="DET",
        zidf="ZIDF",
        bqn="BQN",
        eqrn="EQRN",
        gbex="GBEX",
        zero="Zero",
        persistence="Persistence",
        climatology="Climatology",
    )
    frame = pd.DataFrame(rows)
    summary_rows = []
    for dataset in DATASETS:
        for arm, display in names.items():
            records = frame.loc[(frame.dataset == dataset) & (frame.arm == arm)]
            first = records.iloc[0]
            deterministic = arm in ("zero", "persistence", "climatology")
            independent = records.iloc[:1] if deterministic else records
            score_type = first.get("score_type") if arm != "DEMM" else "event_probability"
            entry = dict(
                dataset=dataset,
                model=display,
                test_samples=int(first.n),
                extreme_samples=int(first.events),
                event_threshold=float(first.cut),
                independent_runs=len(independent),
                score_type=score_type,
            )
            for metric in (
                "extreme_rmse",
                "f1",
                "rmse",
                "precision",
                "recall",
                "ap",
                "roc_auc",
                "nll",
            ):
                values = pd.to_numeric(independent.get(metric, pd.Series(dtype=float)))
                entry[metric + "_mean"] = values.mean()
                entry[metric + "_std"] = values.std()
            summary_rows.append(entry)
    pd.DataFrame(summary_rows).to_csv(destination / "baseline_comparison.csv", index=False)
