"""Frozen-model initial-state interventions on native forecast means and event probabilities."""

import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from experiment.config import CFG
from experiment.threshold.data import Panel
from experiment.threshold.model import Forecast
from experiment.threshold.training import DATA, sha

from .evaluate import ARMS, forced_path

DOSES = dict(
    clean=(0.0, 0.0),
    h_pos05=(0.05, 0.0),
    h_neg05=(-0.05, 0.0),
    h_pos10=(0.1, 0.0),
    h_neg10=(-0.1, 0.0),
    h_pos20=(0.2, 0.0),
    h_neg20=(-0.2, 0.0),
    v_pos10=(0.0, 0.1),
    v_neg10=(0.0, -0.1),
)
US_PROBES = ("clean", "h_pos10", "h_neg10")
EDGES = np.array([0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1])
SAT = 0.95


def readout(h, relaxed):
    if not relaxed:
        return h.tanh()
    boundary = np.arctanh(SAT)
    outside = h.sign() * (SAT + (1 - SAT**2) * (h.abs() - boundary))
    return torch.where(h.abs() > boundary, outside, h.tanh())


@torch.inference_mode()
def intervened(panel, model):
    blocks = defaultdict(list)
    seventh = torch.linalg.matrix_power(model.observer.matrix(), 7)[0]
    for idx, raster, local, y in panel.batches("test"):
        anchor = torch.full((len(raster),), panel.cut, device=y.device)
        clean = model(raster, local, anchor, torch.full_like(anchor, 0.9))
        path, weight = forced_path(model, local)
        h = path[..., -1, 0]
        base = h.tanh()
        clean_u = clean.u.float()
        torch.testing.assert_close(clean_u, panel.cut * (weight * base).exp(), rtol=3e-6, atol=1e-6)
        valid = y.isfinite()
        ids = idx[:, None] * y.shape[1] + torch.arange(y.shape[1], device=y.device)
        for name, array in (("id", ids), ("y", y), ("saturated", base.abs() >= SAT)):
            blocks[name].append(array[valid].cpu().numpy())
        modes = (
            ("original", "relaxed")
            if panel.dataset == "america" and model.arm == "P_free"
            else ("original",)
        )
        for mode in modes:
            for dose in DOSES if mode == "original" else US_PROBES:
                dh, dv = DOSES[dose]
                if mode == "original" and dose == "clean":
                    law = clean
                else:
                    changed = readout(h + dh * seventh[0] + dv * seventh[1], mode == "relaxed")
                    u = clean_u * ((changed - base) * weight).exp()
                    law = model.core(raster, local, u)
                outputs = torch.stack((law.mean(), law.exceedance(panel.cut)), -1)
                blocks[mode, dose].append(outputs[valid].cpu().numpy())
        extreme = valid & (y > panel.cut)
        mean0 = clean.mean()[extreme]
        angular_sum = torch.zeros_like(mean0)
        for angle in np.arange(16) * (2 * np.pi / 16):
            shift = 0.1 * (np.cos(angle) * seventh[0] + np.sin(angle) * seventh[1])
            u = clean_u * ((readout(h + shift, False) - base) * weight).exp()
            pred = model.core(raster, local, u).mean()[extreme]
            angular_sum += (pred - mean0).abs()
        blocks["angular_abs_shift"].append((angular_sum / 16).cpu().numpy())
    result = {k: np.concatenate(v) for k, v in blocks.items()}
    for k in result:
        if isinstance(k, tuple):
            a = result[k]
            assert np.isfinite(a).all() and (a[:, 1] >= 0).all() and (a[:, 1] <= 1).all()
    return result


def calibration(p, event):
    observed = event.mean()
    which = np.searchsorted(EDGES[1:-1], p, side="right")
    bins, ece = [], 0.0
    for k in np.unique(which):
        mask = which == k
        avg, rate = p[mask].mean(), event[mask].mean()
        n = int(mask.sum())
        ece += mask.mean() * abs(avg - rate)
        bins.append(
            dict(
                bin_index=k,
                left=EDGES[k],
                right=EDGES[k + 1],
                n=n,
                events=int(event[mask].sum()),
                mean_prob=avg,
                observed=rate,
            )
        )
    return dict(
        mean_prob=p.mean(),
        observed=observed,
        bias=p.mean() - observed,
        ece=ece,
        brier=np.mean((p - event) ** 2),
    ), bins


def usa_calibration(results, seed, event, tables):
    sat = results["P_free"]["saturated"]
    for group, keep in (("all", np.ones_like(sat)), ("saturated", sat), ("unsaturated", ~sat)):
        if not keep.any():
            continue
        for arm, res in results.items():
            for mode in ("original", "relaxed") if arm == "P_free" else ("original",):
                baseline = res[mode, "clean"][keep, 1]
                for dose in US_PROBES:
                    p = res[mode, dose][keep, 1]
                    metrics, bins = calibration(p, event[keep])
                    key = dict(
                        seed=seed,
                        arm=arm,
                        readout=mode,
                        group=group,
                        dose=dose,
                        has_saturated=sat.any(),
                    )
                    row = dict(
                        **key,
                        n=int(keep.sum()),
                        events=int(event[keep].sum()),
                        **metrics,
                        prob_abs_shift=np.abs(p - baseline).mean(),
                        prob_shift_p95=np.quantile(np.abs(p - baseline), 0.95),
                    )
                    tables["us_calibration"].append(row)
                    tables["us_reliability_bins"].extend({**key, **b} for b in bins)
        if group == "unsaturated":
            free = results["P_free"]
            np.testing.assert_array_equal(
                free["original", "clean"][keep], free["relaxed", "clean"][keep]
            )


def extreme_scores(res, cut, key, tables):
    y = res["y"]
    event = y > cut
    actual = y[event]
    clean = res["original", "clean"][event, 0]
    clean_rmse = np.mean((clean - actual) ** 2) ** 0.5
    angular = res["angular_abs_shift"]
    assert len(angular) == len(clean) and np.isfinite(angular).all()
    tables["angular_by_seed"].append(
        dict(
            **key,
            n_extreme=len(clean),
            mean_abs_shift=angular.mean(),
            p95_abs_shift=np.quantile(angular, 0.95),
        )
    )
    for dose, (dh, dv) in DOSES.items():
        pred = res["original", dose][event, 0]
        delta = pred - clean
        abs_delta = np.abs(delta)
        rmse = np.mean((pred - actual) ** 2) ** 0.5
        tables["extreme_by_seed"].append(
            dict(
                **key,
                dose=dose,
                dh=dh,
                dv=dv,
                n_extreme=len(clean),
                cut=cut,
                mean_abs_shift=abs_delta.mean(),
                shift_over_cut=abs_delta.mean() / cut,
                signed_shift=delta.mean(),
                p95_abs_shift=np.quantile(abs_delta, 0.95),
                extreme_rmse=rmse,
                rmse_change=rmse - clean_rmse,
            )
        )


def paired_summary(frame, groups, measures, index="arm", a="P", b="P_free"):
    rows = []
    for labels, block in frame.groupby(groups):
        for metric in measures:
            pairs = block.pivot(index="seed", columns=index, values=metric)
            assert pairs[[a, b]].notna().all().all()
            diff = pairs[b] - pairs[a]
            half = t.ppf(0.975, len(diff) - 1) * diff.sem()
            rows.append(
                dict(zip(groups, labels if isinstance(labels, tuple) else (labels,)))
                | dict(
                    metric=metric,
                    left=a,
                    right=b,
                    left_mean=pairs[a].mean(),
                    right_mean=pairs[b].mean(),
                    difference=diff.mean(),
                    lower=diff.mean() - half,
                    upper=diff.mean() + half,
                    right_gt_left=int((diff > 0).sum()),
                    n_pairs=len(diff),
                )
            )
    return pd.DataFrame(rows)


def time_interval(clock, comparisons):
    """Within each timestamp draw, compute each seed's masked mean, then average."""
    clock, group = np.unique(clock, return_inverse=True)
    totals = np.stack(
        [
            np.stack(
                (np.bincount(group, weights=diff * keep), np.bincount(group, weights=keep)), axis=-1
            )
            for diff, keep in comparisons
        ],
        axis=1,
    )
    prefix = np.concatenate((np.zeros_like(totals[:1]), totals.cumsum(axis=0)))
    length = max(7, round(np.sqrt(len(clock))))
    full, rem = divmod(len(clock), length)
    rng = np.random.default_rng(20261123)
    start = rng.integers(0, len(clock) - length + 1, (2000, full))
    draw = (prefix[start + length] - prefix[start]).sum(axis=1)
    if rem:
        start = rng.integers(0, len(clock) - rem + 1, 2000)
        draw += prefix[start + rem] - prefix[start]
    valid = (draw[..., 1] > 0).all(axis=1)
    interval = np.quantile((draw[valid, :, 0] / draw[valid, :, 1]).mean(axis=1), [0.025, 0.975])
    total = totals.sum(axis=0)
    return dict(
        block_length=length,
        n_times=len(clock),
        valid_draws=int(valid.sum()),
        difference=(total[:, 0] / total[:, 1]).mean(),
        lower=interval[0],
        upper=interval[1],
    )


def run(out, destination):
    result = destination / "forecast_sensitivity"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    result.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    prior = (
        pd.read_csv(destination / "perturbations.csv")
        .query("scenario=='initial_h'")
        .set_index(["dataset", "seed", "arm"])
    )
    for dataset in CFG["datasets"]:
        panel = Panel(DATA, dataset, CFG)
        time_comparisons = defaultdict(list)
        for seed in CFG["seeds"]:
            results = {}
            for arm in ARMS:
                folder = out / dataset / arm / str(seed)
                fit = json.loads((folder / "fit.json").read_text())
                assert sha(folder / "best.pt") == fit["sha256"]
                key = dict(dataset=dataset, seed=seed, arm=arm)
                assert all(fit[k] == v for k, v in key.items())
                model = Forecast(panel, arm, CFG).cuda().eval()
                model.load_state_dict(torch.load(folder / "best.pt", weights_only=True)["weights"])
                res = intervened(panel, model)
                with np.load(folder / "test.npz") as old:
                    for k in ("id", "y"):
                        np.testing.assert_array_equal(res[k], old[k])
                    np.testing.assert_array_equal(
                        res["original", "clean"], np.stack((old["mean"], old["prob"]), -1)
                    )
                delta = res["original", "h_pos10"] - res["original", "clean"]
                old = prior.loc[dataset, seed, arm]
                drift_mean, drift_prob = np.abs(delta).mean(axis=0)
                np.testing.assert_allclose(
                    drift_mean, old.mean_shift * panel.cut, rtol=3e-4, atol=2e-6
                )
                np.testing.assert_allclose(drift_prob, old.prob_shift, rtol=3e-4, atol=2e-8)
                extreme_scores(res, panel.cut, key, tables)
                results[arm] = res
            free, p = results["P_free"], results["P"]
            np.testing.assert_array_equal(free["id"], p["id"])
            np.testing.assert_array_equal(free["y"], p["y"])
            event = free["y"] > panel.cut
            diff = np.abs(
                free["original", "h_pos10"][:, 0] - free["original", "clean"][:, 0]
            ) - np.abs(p["original", "h_pos10"][:, 0] - p["original", "clean"][:, 0])
            if not time_comparisons:
                common_ids, common_y = free["id"], free["y"]
            np.testing.assert_array_equal(free["id"], common_ids)
            np.testing.assert_array_equal(free["y"], common_y)
            time_comparisons["extreme_shift_free_minus_P"].append((diff, event))
            if dataset == "america":
                usa_calibration(results, seed, event, tables)
                sat = free["saturated"]
                if sat.any():
                    usual = free["original", "clean"][:, 1]
                    relaxed = free["relaxed", "clean"][:, 1]
                    brier_diff = (relaxed - event) ** 2 - (usual - event) ** 2
                    time_comparisons["sat_brier_relaxed_minus_original"].append((brier_diff, sat))
                    shift_diff = np.abs(free["relaxed", "h_pos10"][:, 1] - relaxed) - np.abs(
                        free["original", "h_pos10"][:, 1] - usual
                    )
                    time_comparisons["sat_prob_shift_relaxed_minus_original"].append(
                        (shift_diff, sat)
                    )
        clock = panel.arr["times"][common_ids // panel.y.shape[1]]
        for contrast, samples in time_comparisons.items():
            tables["time_intervals"].append(
                dict(
                    dataset=dataset,
                    contrast=contrast,
                    n_seeds=len(samples),
                    **time_interval(clock, samples),
                )
            )
        print(dataset, "complete", flush=True)
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(result / f"{name}.csv", index=False)
    scores = pd.DataFrame(tables["extreme_by_seed"])
    paired_summary(
        scores,
        ["dataset", "dose"],
        [
            "mean_abs_shift",
            "p95_abs_shift",
            "signed_shift",
            "extreme_rmse",
            "rmse_change",
            "shift_over_cut",
        ],
    ).to_csv(result / "paired_extreme.csv", index=False)
    paired_summary(
        pd.DataFrame(tables["angular_by_seed"]), ["dataset"], ["mean_abs_shift", "p95_abs_shift"]
    ).to_csv(result / "paired_angular.csv", index=False)
    cal = pd.DataFrame(tables["us_calibration"])
    measures = ["mean_prob", "bias", "ece", "brier", "prob_abs_shift", "prob_shift_p95"]
    cal = cal.loc[(cal.group == "all") | cal.has_saturated]
    paired_summary(cal.query("readout=='original'"), ["group", "dose"], measures).to_csv(
        result / "paired_us_calibration.csv", index=False
    )
    paired_summary(
        cal.query("arm=='P_free'"),
        ["group", "dose"],
        measures,
        index="readout",
        a="original",
        b="relaxed",
    ).to_csv(result / "paired_us_readout.csv", index=False)
    paired_summary(
        cal.query("arm=='P_free' and readout=='original' and group!='all'"),
        ["dose"],
        measures,
        index="group",
        a="saturated",
        b="unsaturated",
    ).to_csv(result / "paired_us_strata.csv", index=False)
