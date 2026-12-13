"""Aggregate paired runs and resample chronological blocks of complete timestamps."""

from contextlib import ExitStack

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student

from .panels import DOSES


def paired_interval(d):
    mean = d.mean()
    if len(d) < 2:
        return mean, np.nan, np.nan, np.nan
    se = d.std(ddof=1) / np.sqrt(len(d))
    half = student.ppf(.975, len(d)-1) * se
    p = 2*student.sf(abs(mean)/se, len(d)-1) if se else float(mean == 0)
    return mean, mean-half, mean+half, p


def holm(values):
    order = np.argsort(values)
    out = np.empty(len(order))
    out[order] = np.minimum(1, np.maximum.accumulate(values[order]*(len(order)-np.arange(len(order)))))
    return out


def resample(sse, count, draws):
    """One common block draw for all arms, seeds, and corruption replicates."""
    n = len(count)
    length = min(n, max(7, round(np.sqrt(n))))
    full, rem = divmod(n, length)
    totals = np.column_stack((count, sse.reshape(n, -1)))
    prefix = np.vstack((np.zeros((1, totals.shape[1])), totals.cumsum(0)))
    result = []
    rng = np.random.default_rng(82451)
    for start in range(0, draws, 16):
        batch = min(16, draws-start)
        ix = rng.integers(0, n-length+1, size=(batch, full))
        sample = (prefix[ix+length]-prefix[ix]).sum(1)
        if rem:
            ix = rng.integers(0, n-rem+1, size=batch)
            sample += prefix[ix+rem]-prefix[ix]
        np.divide(sample[:,1:], sample[:,:1], out=sample[:,1:], where=sample[:,:1]>0)
        sample[sample[:,0]==0] = np.nan
        result.append(np.sqrt(np.maximum(sample[:,1:], 0)).reshape(batch, *sse.shape[1:]).mean(-1))
    return np.concatenate(result), length


def inference(root, dataset, seeds, reps, draws):
    rows, per_seed = [], []
    with ExitStack() as stack:
        files = [[stack.enter_context(np.load(root/dataset/arm/str(s)/"time_sse.npz"))
                  for s in seeds] for arm in ("P_free", "P")]
        count = files[0][0]["events"]
        clock = files[0][0]["times"]
        for fs in files:
            for f in fs:
                np.testing.assert_array_equal(f["events"], count)
                np.testing.assert_array_equal(f["times"], clock)
        def series(keys):
            return np.stack([np.stack([np.stack([f[k] for k in keys], -1) for f in fs], 1)
                             for fs in files], 1)  # time, arm, seed, rep
        def effect(sse):
            point = np.sqrt(sse.sum(0)/count.sum()).mean(-1)
            boot, length = resample(sse, count, draws)
            return point[0]-point[1], (boot[:,0]-boot[:,1]).mean(-1), length
        clean, clean_draw, length = effect(series(["clean_0_0_all"]))
        def add(kind, route, dose, ds, bs):
            ok = bs[np.isfinite(bs)]
            lo, hi = np.quantile(ok, [.025,.975]) if len(ok) else (np.nan,np.nan)
            gain, low, high, p = paired_interval(ds)
            key = dict(dataset=dataset, kind=kind, route=route, dose=dose)
            rows.append(dict(**key, gain=gain, seed_low=low, seed_high=high, seed_p=p,
                             time_low=lo, time_high=hi, block_length=length, valid_draws=len(ok),
                             n_times=len(clock), n_pairs=len(ds)))
            per_seed.extend(dict(**key, seed=s, gain=v) for s,v in zip(seeds,ds))
        for kind, doses in DOSES.items():
            for route in ("all", "observer"):
                ds_values, bs_values = [clean*0], [clean_draw*0]
                for dose in doses:
                    pert, boot, _ = effect(series([f"{kind}_{dose}_{r}_{route}" for r in range(reps)]))
                    ds, bs = pert-clean, boot-clean_draw
                    add(kind, route, str(dose), ds, bs)
                    ds_values.append(ds)
                    bs_values.append(bs)
                x = np.array([1 if kind == "outlier" else 0, *doses])
                add(kind, route, "AUC", np.trapz(ds_values, x, axis=0)/np.ptp(x),
                    np.trapz(bs_values, x, axis=0)/np.ptp(x))
    return rows, per_seed


def gather(root, name):
    pieces = []
    for p in sorted(root.glob(f"*/*/*/{name}.csv")):
        seed, arm, ds = (a.name for a in list(p.parents)[:3])
        pieces.append(pd.read_csv(p).assign(dataset=ds, arm=arm, seed=int(seed)))
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


DATASET_LABELS = {"america": "US rainfall", "australia": "Australian rainfall",
                  "stations_local": "Local rainfall", "hourly_users": "Hourly users"}
ROUTE_LABELS = {"all": "All model inputs", "observer": "Threshold branch only"}
DOSE_LABELS = {
    "gaussian": "Multiplicative noise SD", "random_missing": "Missing probability",
    "block_missing": "Contiguous missing steps", "outlier": "Outlier multiplier",
}
# Columns name the forecaster and its threshold mechanism, respectively.
ARM_LABELS = {
    "P": ("Ours(DyAT-Mix)", "ECTL"),
    "P_free": ("DyAT-Mix (free transition)", "Gated free transition"),
    "P_static": ("DyAT-Mix (static readout)", "Gated static readout"),
    "loss_only": ("DEMM (loss only)", "Fixed anchor (loss only)"),
    "DEMM": ("DEMM", "DEMM"),
    "recurrent_threshold": ("DyAT-Mix (RNN learner)", "Gated RNN"),
    "contractive_nogate": ("DyAT-Mix (no gate)", "Contractive transition, no gate"),
    "free_nogate": ("DyAT-Mix (free transition, no gate)", "Free transition, no gate"),
    "ema": ("DyAT-Mix (EMA learner)", "Gated EMA"),
    "scalar": ("DyAT-Mix (scalar learner)", "Gated scalar transition"),
    "diagonal": ("DyAT-Mix (diagonal learner)", "Gated diagonal transition"),
}
ARM_COLORS = dict(zip(ARM_LABELS, ["#287E7C", "#AA662C", "#715EA9", "#B15567", "#415C78",
                                  "#477DB1", "#638445", "#B18D29", "#927563", "#6E95A5", "#A674A5"]))


def curves(folder, frame, *, x, y, name, context, xlabel, ylabel, learner=False, reference=None):
    fig, ax = plt.subplots(figsize=(8.4, 4.15))
    fig.subplots_adjust(left=.115, right=.658, bottom=.155, top=.905)
    means = frame.groupby(["arm", x])[y].mean()
    for arm, labels in ARM_LABELS.items():
        if arm not in means.index.get_level_values("arm"):
            continue
        series = means.loc[arm]
        ax.plot(series.index, series, marker="o" if len(series) < 20 else None,
                ms=3, lw=1.8 if arm == "P" else 1.2, color=ARM_COLORS[arm],
                label=labels[1 if learner else 0])
    if reference is not None:
        label, series = reference
        ax.plot(series.index, series, color="#29343C", ls="--", lw=1.4, label=label)
    ax.set_title(context, loc="left", fontsize=10, pad=8)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Threshold learner" if learner else "Forecast model",
              loc="center left", bbox_to_anchor=(1.015, .5), fontsize=8, title_fontsize=8.5,
              frameon=False)
    fig.savefig(folder/f"{name}.png", dpi=150)
    plt.close(fig)


def plot_results(out, datasets, real, prop, track):
    for ds in datasets:
        dataset = DATASET_LABELS.get(ds, ds)
        unit = {"hourly_users": "users", "america": "mm", "australia": "mm",
                "stations_local": "mm"}.get(ds, "target units")
        drive = prop[(prop.dataset == ds) & (prop.kind == "drive")]
        theory = drive[drive.arm == "P"].groupby("lag").theory_state.mean()
        curves(out, drive, x="lag", y="state_sensitivity", name=f"{ds}_drive",
               context=f"{dataset} · Drive perturbation", xlabel="Perturbed history lag",
               ylabel="Mean final-state L2 change", learner=True,
               reference=("ECTL theory (fitted radius)", theory))
        positions = prop[(prop.dataset == ds) & (prop.kind == "observation")]
        for route, block in positions.groupby("route"):
            for metric, ylabel in [
                ("state_sensitivity", "Mean final-state L2 change"),
                ("threshold_sensitivity", r"Mean $|\log(u_{\mathrm{pert}}/u_{\mathrm{clean}})|$"),
                ("mean_abs_change", f"Mean absolute forecast change ({unit})"),
            ]:
                curves(out, block, x="lag", y=metric, name=f"{ds}_position_{route}_{metric}",
                       context=f"{dataset} · {ROUTE_LABELS[route]}", xlabel="Perturbed history lag",
                       ylabel=ylabel, learner=metric != "mean_abs_change")
        population = real[(real.dataset == ds) & (real.route == "all") & (real.group == "all")]
        clean = population[population.kind == "clean"]
        for kind, xlabel in DOSE_LABELS.items():
            baseline = clean.assign(dose=1 if kind == "outlier" else 0)
            frame = pd.concat([baseline, population[population.kind == kind]])
            curves(out, frame, x="dose", y="extreme_rmse", name=f"{ds}_{kind}",
                   context=f"{dataset} · All model inputs", xlabel=xlabel,
                   ylabel=f"Extreme forecast RMSE ({unit})")
    scenario = {"sim_fixed": "Fixed splice", "sim_slow": "Slowly varying splice",
                "sim_step": "Stepwise splice"}
    for ds, frame in track[(track.noise == .2) & (track.t < 727)].groupby("dataset"):
        truth = frame[frame.arm == "P"].groupby("t").true_u.mean()
        curves(out, frame, x="t", y="estimated_u", name=ds, learner=True,
               context=f"{scenario[ds]} · 20% history noise", xlabel="Test time step",
               ylabel="Splice threshold, u", reference=("True simulated splice", truth))


def seed_summary(data, keys, values):
    # Average corruption replicates within seed before describing training variability.
    seed_means = data.groupby([*keys,"seed"])[values].mean()
    result = seed_means.groupby(level=keys).agg(["mean","std","count"])
    result.columns = ["_".join(c) for c in result.columns]
    return result.reset_index()


def summarize(root, datasets, seeds, reps, draws):
    out = root/"summary"
    out.mkdir(exist_ok=True)
    metrics = gather(root, "metrics")
    real = metrics[~metrics.dataset.str.startswith("sim_")].copy()
    sim = metrics[metrics.dataset.str.startswith("sim_")].copy()
    real.to_csv(out/"real_by_seed_and_rep.csv", index=False)
    sim.to_csv(out/"simulation_by_seed_and_rep.csv", index=False)
    names = ["n","events","missing_fraction","degradation_pct","rmse","extreme_rmse","ap","f1",
             "brier","nll","threshold_sensitivity","state_sensitivity","mean_abs_change","prob_abs_change"]
    seed_summary(real, ["dataset","arm","route","kind","dose","group"], names).to_csv(
        out/"robustness_summary.csv", index=False)
    seed_summary(sim, ["dataset","arm","noise"], ["tracking_rmse","steady_bias","steady_abs_error",
                 "threshold_sensitivity","extreme_rmse","rmse","brier"]).to_csv(
                     out/"simulation_summary.csv",index=False)
    published = pd.read_csv(root.parent.parent/"result"/"per_seed_scores.csv") if (
        root.parent.parent/"result"/"per_seed_scores.csv").is_file() else None
    if published is not None:
        keys = ["dataset","arm","seed"]
        vals = ["decision","extreme_rmse","rmse","f1","ap","nll"]
        comparison = real[(real.kind=="clean")&(real.group=="all")][keys+vals].merge(
            published[keys+vals], on=keys, suffixes=("_rebuilt","_published"), validate="one_to_one")
        for v in vals:
            comparison[v+"_difference"] = comparison[v+"_rebuilt"] - comparison[v+"_published"]
        comparison.to_csv(out/"clean_reproduction.csv",index=False)
    factors = {"P":"contract_gate", "P_free":"free_gate", "free_nogate":"free_off",
               "contractive_nogate":"contract_off"}
    factors_data = real[real.arm.isin(factors)].assign(factor=lambda x:x.arm.map(factors))
    parts = []
    for name in ("extreme_rmse", "threshold_sensitivity", "rmse", "brier"):
        grid = factors_data.pivot(index=["dataset","seed","route","kind","dose","rep","group"],
                                  columns="factor", values=name)
        grid["contraction_effect_gate_on"] = grid.free_gate - grid.contract_gate
        grid["contraction_effect_gate_off"] = grid.free_off - grid.contract_off
        grid["gate_effect_free"] = grid.free_off - grid.free_gate
        grid["gate_effect_contractive"] = grid.contract_off - grid.contract_gate
        grid["interaction"] = grid.contraction_effect_gate_on - grid.contraction_effect_gate_off
        parts.append(grid.reset_index().assign(metric=name))
    pd.concat(parts).to_csv(out/"factorial_contrasts.csv", index=False)
    prop = gather(root, "propagation")
    prop.to_csv(out/"propagation.csv", index=False)
    gates = gather(root, "gate")
    gates.to_csv(out/"gate_by_seed.csv", index=False)
    track = gather(root, "tracking")
    response = gather(root, "response")
    response.to_csv(out/"step_response.csv", index=False)
    plot_results(out, datasets, real, prop, track)
    rows, per_seed = [], []
    for ds in datasets:
        a,b = inference(root, ds, seeds, reps, draws)
        rows.extend(a)
        per_seed.extend(b)
    summary = pd.DataFrame(rows)
    for _, sub in summary.groupby(summary.dose=="AUC"):
        valid = sub.seed_p.dropna()
        summary.loc[valid.index,"seed_p_holm"] = holm(valid.to_numpy())
    summary.to_csv(out/"paired_gain_intervals.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out/"paired_gains_by_seed.csv", index=False)
