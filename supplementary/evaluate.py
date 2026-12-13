"""Paired frozen-model evaluations on the benchmark test populations."""

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from .observers import trace
from .panels import DOSES, corrupt, raster_from


@torch.inference_mode()
def forecast(panel, model, mapping, kind="clean", dose=0, rep=0, route="all", impulse=None,
             simulation_history=None):
    blocks = defaultdict(list)
    for ids, x, local, y in panel.batches("test"):
        changed = local
        anchor = torch.full((len(x),), panel.cut, device=y.device)
        tau = torch.full_like(anchor, .9)
        if simulation_history is not None:
            changed = simulation_history[ids-int(panel.arr["test"][0]), None]
        elif kind not in ("clean", "drive"):
            changed = corrupt(local, model.norm, kind, dose, rep, int(ids[0]))
        state, u = trace(model, changed, anchor, tau, impulse)
        if kind == "clean":
            torch.testing.assert_close(u, model.threshold(local, anchor, tau), atol=2e-4, rtol=2e-5)
            if mapping is not None:
                torch.testing.assert_close(raster_from(local, mapping), x, rtol=2e-5, atol=2e-5)
        if kind != "drive" and model.arm in ("P", "P_free", "recurrent_threshold"):
            u = model.threshold(changed, anchor, tau)
        if route == "all" and changed is not local:
            x, local_core = raster_from(changed, mapping), changed
        else:
            local_core = local
        law = model.core(x, local_core, u)
        valid = y.isfinite()
        outputs = dict(u=u, mean=law.mean(), prob=law.exceedance(panel.cut), ll=law.log_prob(y))
        if state is not None:
            outputs["state"] = state
        if kind == "clean":
            mask = local[..., 1] > .5
            log = local[..., 0] * model.norm["log1p_std"] + model.norm["log1p_mean"]
            outputs.update(y=y, count=(mask & (log > 1e-6)).sum(-1), missing=(~mask).sum(-1),
                           index=ids[:, None].expand_as(y))
        for name, value in outputs.items():
            blocks[name].append(value[valid].cpu().numpy())
    pred = {k: np.concatenate(v) for k, v in blocks.items()}
    for k in ("u", "mean", "prob", "state"):
        if k in pred and not np.isfinite(pred[k]).all():
            raise FloatingPointError(f"Nonfinite {k} in {panel.dataset}/{model.arm}/{kind}/{dose}")
    return pred


def metrics(base, pred, keep, cut, decision):
    size = int(keep.sum())
    if not size:
        return dict(n=0, events=0)
    y = base["y"][keep]
    event = y > cut
    p, mean = pred["prob"][keep], pred["mean"][keep]
    sq = (mean - y) ** 2
    flagged = p >= decision
    denom = event.sum() + flagged.sum()
    u = pred["u"][keep].astype(float)
    clean_u = base["u"][keep].astype(float)
    return dict(n=size, events=int(event.sum()), missing_fraction=base["missing"][keep].mean()/7,
                cut=cut, decision=decision, rmse=np.sqrt(sq.mean()),
                extreme_rmse=np.sqrt(sq[event].mean()) if event.any() else np.nan,
                ap=average_precision_score(event, p) if event.any() else np.nan,
                f1=2*(event & flagged).sum()/denom if denom else np.nan,
                brier=np.mean((p-event)**2), nll=-pred["ll"][keep].mean(),
                threshold_sensitivity=np.abs(np.log(u/clean_u)).mean(),
                state_sensitivity=(np.linalg.norm(pred["state"][keep]-base["state"][keep],axis=-1).mean()
                                   if "state" in pred else np.nan),
                mean_abs_change=np.abs(mean-base["mean"][keep]).mean(),
                prob_abs_change=np.abs(p-base["prob"][keep]).mean())


def groups(count):
    return dict(all=np.ones(len(count), bool), G1=count == 0, G2=(count >= 1) & (count <= 2),
                G3=(count >= 3) & (count <= 4), G4=count >= 5)


def frame(rows, path):
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


def evaluate_real(panel, model, decision, mapping, folder, reps=3, angles=8):
    clean = forecast(panel, model, mapping)
    masks = groups(clean["count"])
    base = {g: metrics(clean, clean, mask, panel.cut, decision) for g, mask in masks.items()}
    rows, propagation, time_sse = [], [], {}
    event = clean["y"] > panel.cut
    clock, ix = np.unique(panel.arr["times"][clean["index"]], return_inverse=True)
    count = np.bincount(ix[event], minlength=len(clock))
    pair = model.arm in ("P", "P_free")

    def record(pred, kind, dose, rep, route):
        for group, mask in masks.items():
            m = metrics(clean, pred, mask, panel.cut, decision) if kind != "clean" else base[group]
            e0 = base[group].get("extreme_rmse", np.nan)
            e1 = m.get("extreme_rmse", np.nan)
            rows.append(dict(group=group, kind=kind, dose=dose, rep=rep, route=route, **m,
                             degradation_pct=100*(e1/e0-1) if e0 > 0 else np.nan))
        if pair:
            key = f"{kind}_{dose}_{rep}_{route}"
            se = (pred["mean"][event]-clean["y"][event])**2
            time_sse[key] = np.bincount(ix[event], weights=se, minlength=len(clock))

    record(clean, "clean", 0, 0, "all")
    for kind, doses in DOSES.items():
        for dose in doses:
            for rep in range(reps):
                for route in ("observer", "all"):
                    if route == "observer" and model.arm in ("DEMM", "loss_only"):
                        pred = clean
                    else:
                        pred = forecast(panel, model, mapping, kind, dose, rep, route)
                    record(pred, kind, dose, rep, route)

    if model.arm in ("P", "P_free", "recurrent_threshold"):
        rho = float(torch.linalg.norm(model.observer.matrix()[:, 0]).detach()) if model.arm == "P" else None
        for j in range(7):
            for route in ("observer", "all"):
                pred = forecast(panel, model, mapping, "position", j, route=route)
                propagation.append(dict(kind="observation", lag=j-7, route=route,
                                        **metrics(clean, pred, masks["all"], panel.cut, decision)))
            for k in range(angles):
                angle = 2*np.pi*k/angles
                delta = (.1*np.cos(angle), .1*np.sin(angle))
                pred = forecast(panel, model, mapping, "drive", route="observer", impulse=(j, delta))
                m = metrics(clean, pred, masks["all"], panel.cut, decision)
                audit = {}
                if rho is not None:
                    norm = np.linalg.norm(pred["state"] - clean["state"], axis=-1)
                    theory = .1 * rho**(6-j)
                    bound = np.log(model.bound)*clean["count"]/(clean["count"]+3)*theory
                    logshift = np.abs(np.log(pred["u"].astype(float)/clean["u"]))
                    error = np.max(np.abs(norm-theory))
                    excess = np.max(logshift-bound)
                    if error > 2e-5 or excess > 2e-5:
                        raise ArithmeticError(f"Single-drive bound failed: {error}, {excess}")
                    audit = dict(rho=rho, theory_state=theory, theory_log_bound=bound.mean(),
                                 max_state_error=error, max_bound_excess=excess)
                propagation.append(dict(kind="drive", lag=j-7, route="observer", angle=angle,
                                        impulse_norm=.1, **audit, **m))
    if pair:
        np.savez_compressed(folder/"time_sse.npz", times=clock, events=count, **time_sse)
    if propagation:
        frame(propagation, folder/"propagation.csv")
    bounds = []
    for n in range(8):
        keep = clean["count"] == n
        gate = (0. if model.arm in ("DEMM", "loss_only") else
                1. if model.arm.endswith("_nogate") else n/(n+3))
        ratio = clean["u"][keep]/panel.cut
        bounds.append(dict(n_positive=n, n=keep.sum(), permitted_lower=model.bound**(-gate),
                           permitted_upper=model.bound**gate,
                           **{f"ratio_q{q}":np.percentile(ratio,q) if len(ratio) else np.nan
                              for q in (0, 5, 50, 95, 100)}))
    frame(bounds, folder/"gate.csv")
    frame(rows, folder/"metrics.csv")


def simulation(panel, model, decision, folder, reps=3):
    clean = forecast(panel, model, None)
    ids = clean["index"]
    truth = panel.true_u[ids]
    t = panel.step[ids]
    keep = np.ones(len(ids), bool)
    rows, curves, changes = [], [], []
    for dose, rep in [(0, 0)] + [(.2, r) for r in range(reps)]:
        pred = clean if dose == 0 else forecast(panel, model, None, "gaussian", dose, rep,
                                               simulation_history=panel.noisy_test_history(dose, rep))
        u = pred["u"]
        steady = (t % 120 >= 30) if panel.dataset == "sim_step" else keep
        rows.append(dict(noise=dose, rep=rep, tracking_rmse=np.sqrt(np.mean((u-truth)**2)),
                         steady_bias=(u-truth)[steady].mean(),
                         steady_abs_error=np.abs(u-truth)[steady].mean(),
                         **metrics(clean, pred, keep, panel.cut, decision)))
        if rep == 0:
            curves.extend(dict(t=at, noise=dose, true_u=a, estimated_u=b) for at,a,b in zip(t,truth,u))
        if panel.dataset == "sim_step":
            # Record right censoring and pre-crossings explicitly for both directions.
            for pos in np.flatnonzero(np.diff(truth) != 0) + 1:
                mid = (truth[pos]+truth[pos-1])/2
                sign = np.sign(truth[pos]-truth[pos-1])
                window = u[pos:pos+120]
                hit = sign*(window-mid) > 0
                crossings = np.flatnonzero(hit[:-2] & hit[1:-1] & hit[2:])
                changes.append(dict(t=t[pos], direction="up" if sign>0 else "down", noise=dose, rep=rep,
                                    pre_crossed=sign*(u[pos-1]-mid)>0, horizon=len(window),
                                    censored=not len(crossings), delay=crossings[0] if len(crossings) else np.nan))
    frame(curves, folder/"tracking.csv")
    if changes:
        frame(changes, folder/"response.csv")
    frame(rows, folder/"metrics.csv")
