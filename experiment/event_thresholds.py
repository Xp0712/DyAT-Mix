"""Describe candidate event definitions and evaluate a common CPU-only reference forecast."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.tree import DecisionTreeRegressor

from experiment.inputs import load_panel

LEVELS = (0.85, 0.90, 0.95)


def observations(dataset):
    station = dataset == "stations_local"
    src, _ = load_panel(dataset)
    train, val = src["train"], src["val"]
    row = np.r_[train, val]
    y = src["y"][: row.max() + 1]
    time = src["times"][row].astype("datetime64[m]")
    assert np.all(time[: len(train)] < time[len(train) :].min())
    if station:
        i, j = np.nonzero(np.isfinite(y[row]))
        past = y[row[i, None] - np.arange(7, 0, -1), j[:, None]]
        return past, y[row[i], j], time[i], i < len(train)
    return src["history"][row], y[row], time, np.isin(row, train)


def audit(dataset):
    past, y, times, train = observations(dataset)
    val = ~train
    clocks = np.unique(times[val])
    split_at = clocks[len(clocks) // 2]
    calibrate = val & (times < split_at)
    evaluate = val & (times >= split_at)
    observed = np.isfinite(past)
    x = np.column_stack([np.log1p(np.where(observed, past, 0)), observed])
    tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=64, random_state=0)
    tree.fit(x[train], np.log1p(y[train]))
    leaf = tree.apply(x)
    size = np.bincount(leaf[train], minlength=tree.tree_.node_count)
    records = []
    for q in LEVELS:
        cut = float(np.quantile(y[train & (y > 0)], q))
        label = y > cut
        count = np.bincount(leaf[train], weights=label[train], minlength=len(size))
        risk = ((count + 2 * label[train].mean()) / (size + 2))[leaf]
        pr, re, candidates = precision_recall_curve(label[calibrate], risk[calibrate])
        f = 2 * pr[:-1] * re[:-1] / np.maximum(pr[:-1] + re[:-1], 1e-15)
        line = candidates[np.argmax(f)]
        totals = [
            int(label[val & np.isin(times, group)].sum()) for group in np.array_split(clocks, 4)
        ]
        assert sum(totals) == int(label[val].sum())
        records.append(
            dict(
                dataset=dataset,
                percentile=int(round(q * 100)),
                cut=cut,
                train_count=int(train.sum()),
                train_events=int(label[train].sum()),
                val_count=int(val.sum()),
                val_events=int(label[val].sum()),
                val_events_by_time_quarter=totals,
                val_distinct_event_times=len(np.unique(times[val & label])),
                val_distinct_times=len(clocks),
                val_ties=int((y[val] == cut).sum()),
                calibration_end=str(times[calibrate].max()),
                evaluation_start=str(split_at),
                eval_count=int(evaluate.sum()),
                eval_events=int(label[evaluate].sum()),
                decision=float(line),
                f1=float(f1_score(label[evaluate], risk[evaluate] >= line)),
                ap=float(average_precision_score(label[evaluate], risk[evaluate])),
            )
        )
    return records


def run(datasets, destination):
    import pandas as pd

    rows = [row for dataset in datasets for row in audit(dataset)]
    for row in rows:
        for i, count in enumerate(row.pop("val_events_by_time_quarter"), 1):
            row[f"val_events_q{i}"] = count
    pd.DataFrame(rows).to_csv(destination / "event_thresholds.csv", index=False)
