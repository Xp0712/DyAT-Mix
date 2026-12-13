"""Paired contrasts and chronological resampling for the observer audit."""

import json

import numpy as np
import pandas as pd
from scipy.stats import t

from experiment.config import CFG
from experiment.inputs import load_panel

NAMES = dict(
    hourly_users="Hourly users",
    australia="Australia",
    america="United States",
    stations_local="Local stations",
)
ARMS = ("P", "P_free")


def contrasts(frame, grouping, metrics):
    records = []
    for keys, block in frame.groupby(grouping):
        for metric in metrics:
            pairs = block.pivot(index="seed", columns="arm", values=metric)
            assert list(pairs.index) == CFG["seeds"] and np.isfinite(pairs).all().all()
            d = pairs.P_free - pairs.P
            half = t.ppf(0.975, len(d) - 1) * d.sem()
            records.append(
                dict(zip(grouping, keys))
                | dict(
                    metric=metric,
                    P=pairs.P.mean(),
                    P_free=pairs.P_free.mean(),
                    free_minus_P=d.mean(),
                    lower=d.mean() - half,
                    upper=d.mean() + half,
                    n_pairs=len(d),
                )
            )
    return records


def timeline_counts(ds, out):
    """Sufficient statistics by target time. Keep all sites and all seeds paired."""
    directory = out / ds
    station = ds == "stations_local"
    panel, _ = load_panel(ds)
    times = panel["times"].astype("datetime64[m]")
    n_sites = panel["y"].shape[1] if station else 1
    for a, arm in enumerate(ARMS):
        for j, seed in enumerate(CFG["seeds"]):
            folder = directory / arm / str(seed)
            fit = json.loads((folder / "fit.json").read_text())
            with np.load(folder / "test.npz") as pred:
                if a == j == 0:
                    ids = pred["id"]
                    clock, group = np.unique(times[ids // n_sites], return_inverse=True)
                    event = pred["y"] > fit["cut"]
                    counts = np.empty((len(clock), 2, len(CFG["seeds"]), 4))
                np.testing.assert_array_equal(ids, pred["id"])
                alarm = pred["prob"] >= fit["validation"]["decision"]
                sq = (pred["y"] - pred["mean"]) ** 2
                for k, value in enumerate((sq * event, event, alarm, alarm & event)):
                    counts[:, a, j, k] = np.bincount(group, weights=value, minlength=len(clock))
    return counts


def bootstrap_time(counts, rng):
    size = len(counts)
    length = max(7, round(np.sqrt(size)))
    prefix = np.concatenate([np.zeros_like(counts[:1]), counts.cumsum(axis=0)])
    n_full, remainder = divmod(size, length)
    samples = []
    for _ in range(100):
        starts = rng.integers(0, size - length + 1, (20, n_full))
        total = (prefix[starts + length] - prefix[starts]).sum(axis=1)
        if remainder:
            last = rng.integers(0, size - remainder + 1, 20)
            total += prefix[last + remainder] - prefix[last]
        sq, events, alarms, tp = total.transpose(3, 0, 1, 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.stack([np.sqrt(sq / events), 2 * tp / (events + alarms)], axis=-1)
        samples.extend((scores[:, 1] - scores[:, 0]).mean(axis=1))
    samples = np.asarray(samples)
    for k, metric in enumerate(("ermse", "f1")):
        finite = samples[np.isfinite(samples[:, k]), k]
        lo, hi = np.quantile(finite, [0.025, 0.975])
        yield dict(
            metric=metric,
            lower=lo,
            upper=hi,
            valid_draws=len(finite),
            n_times=size,
            block_length=length,
            draws=len(samples),
        )


def run(out, destination):
    def read(name):
        return pd.read_csv(destination / f"{name}.csv")

    matrices, pert, time, traj = map(
        read, ("matrices", "perturbations", "time_blocks", "trajectories")
    )
    records = contrasts(
        pert,
        ["dataset", "scenario"],
        [
            "ermse",
            "f1",
            "rmse",
            "ermse_loss",
            "f1_loss",
            "mean_shift",
            "u_shift",
            "prob_shift",
            "rmse_loss",
        ],
    )
    records += contrasts(
        time.rename(columns={"period": "scenario"}),
        ["dataset", "scenario"],
        ["ermse", "f1", "rmse"],
    )
    records += contrasts(
        traj.query("step == 7").assign(scenario="final_state"),
        ["dataset", "scenario"],
        ["norm_q95", "saturated"],
    )
    pd.DataFrame(records).to_csv(destination / "paired_seed_intervals.csv", index=False)
    temporal = []
    for ds in NAMES:
        counts = timeline_counts(ds, out)
        for name, rows in (("full", counts), ("late", np.array_split(counts, 3)[-1])):
            for record in bootstrap_time(rows, np.random.default_rng(20261123)):
                temporal.append(dict(dataset=ds, period=name, **record))
    pd.DataFrame(temporal).to_csv(destination / "paired_time_intervals.csv", index=False)
