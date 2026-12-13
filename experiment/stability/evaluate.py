"""Paired post-training stability audit of the frozen P and P_free observers."""

import itertools
import json

import numpy as np
import pandas as pd
import torch

from experiment.config import CFG
from experiment.threshold.data import Panel
from experiment.threshold.model import Forecast
from experiment.threshold.training import DATA, score, sha

ARMS = ("P", "P_free")
SCENARIOS = ("clean", "gain25", "missing1", "missing3", "initial_h")
STEPS = (0, 1, 2, 3, 4, 5, 6, 7, 14, 28, 56)


def audit_matrix(matrix):
    a = matrix.detach().double().cpu().numpy()
    eig = np.linalg.eigvals(a)
    radius = float(np.abs(eig).max())
    gains = {k: np.linalg.norm(np.linalg.matrix_power(a, k), 2) for k in STEPS}
    return dict(zip(("a11", "a12", "a21", "a22"), a.flat)) | dict(
        eig1_real=eig[0].real,
        eig1_imag=eig[0].imag,
        eig2_real=eig[1].real,
        eig2_imag=eig[1].imag,
        radius=radius,
        stable=radius < 1,
        step_amplifies=gains[1] > 1,
        **{f"gain{k}": v for k, v in gains.items()},
    )


def forced_path(model, local):
    """Reconstruct the unrolled two-state recurrence and its seven-step readout."""
    cut, norm = model.cut, model.norm
    mask = local[..., 1] > 0.5
    raw = (local[..., 0] * norm["log1p_std"] + norm["log1p_mean"]).expm1().clamp_min(0)
    level = torch.log1p(raw / cut) * mask
    positive = mask & (level > 1e-7)
    delta = torch.diff(level, prepend=level[..., :1], dim=-1)
    pair = mask & torch.cat((mask[..., :1], mask[..., :-1]), -1)
    a, b, d = model.observer.response
    score_at_lag = positive * (torch.sigmoid((level - np.log(2)) / 0.2) - 0.1)
    forces = torch.stack((a * score_at_lag + d * mask, b * pair * delta.tanh()), -1)
    matrix = model.observer.matrix()
    state = torch.zeros_like(forces[..., 0, :])
    path = []
    for force in forces.unbind(-2):
        state = state @ matrix.T + force
        path.append(state)
    count = positive.sum(-1)
    return torch.stack(path, dim=-2), np.log(model.bound) * count / (count + 3)


def change_inputs(x, local, scenario, norm):
    x, local = x.clone(), local.clone()
    if scenario.startswith("missing"):
        count = int(scenario[-1])
        x[:, :, -count:] = 0
        local[..., -count:, :] = 0
    else:
        assert scenario == "gain25"
        for z, mask in ((x[:, 0], x[:, 1]), (local[..., 0], local[..., 1])):
            raw = (z * norm["log1p_std"] + norm["log1p_mean"]).expm1().clamp_min(0)
            updated = ((1.25 * raw).log1p() - norm["log1p_mean"]) / norm["log1p_std"]
            z.copy_(torch.where(mask > 0.5, updated, z))
    return x, local


def predict_batches(panel, model):
    columns = ("mean", "prob", "u")
    predictions = {s: [] for s in SCENARIOS}
    ids, truths, paths = [], [], []
    for idx, x, local, y in panel.batches("test"):
        anchor = torch.full((len(x),), panel.cut, device=x.device)
        tau = torch.full_like(anchor, 0.9)
        valid = y.isfinite()
        ids.append(
            (idx[:, None] * y.shape[1] + torch.arange(y.shape[1], device=x.device))[valid]
            .cpu()
            .numpy()
        )
        truths.append(y[valid].cpu().numpy())
        path, weight = forced_path(model, local)
        h = path[..., -1, 0]
        paths.append(path[valid].cpu().numpy())
        for scenario in SCENARIOS:
            if scenario == "initial_h":
                shift = 0.1 * torch.linalg.matrix_power(model.observer.matrix(), 7)[0, 0]
                law = model.core(x, local, panel.cut * (weight * (h + shift).tanh()).exp())
            else:
                xx, ll = (
                    (x, local)
                    if scenario == "clean"
                    else change_inputs(x, local, scenario, model.norm)
                )
                law = model(xx, ll, anchor, tau)
                if scenario == "clean":
                    torch.testing.assert_close(
                        law.u.float(), panel.cut * (weight * h.tanh()).exp(), rtol=3e-6, atol=1e-6
                    )
            values = torch.stack([law.mean(), law.exceedance(panel.cut), law.u], -1)
            predictions[scenario].append(values[valid].cpu().numpy())
    preds = {s: dict(zip(columns, np.concatenate(blocks).T)) for s, blocks in predictions.items()}
    for p in preds.values():
        if not all(np.isfinite(v).all() for v in p.values()):
            raise ValueError("Nonfinite predictions")
    return np.concatenate(ids), np.concatenate(truths), np.concatenate(paths), preds


def metrics(p, y, cut, decision):
    sq = (p["mean"] - y) ** 2
    events = y > cut
    alarm = p["prob"] >= decision
    tp = np.count_nonzero(events & alarm)
    denom = int(events.sum() + alarm.sum())
    return dict(
        n=len(y),
        events=int(events.sum()),
        rmse=np.sqrt(sq.mean()),
        ermse=np.sqrt(sq[events].mean()) if events.any() else np.nan,
        f1=2 * tp / denom if denom else np.nan,
    )


def score_scenarios(preds, y, cut, decision, key):
    clean = preds["clean"]
    baseline = metrics(clean, y, cut, decision)
    for scenario, p in preds.items():
        m = metrics(p, y, cut, decision)
        yield dict(
            **key,
            scenario=scenario,
            **m,
            rmse_loss=(m["rmse"] - baseline["rmse"]) / cut,
            ermse_loss=(m["ermse"] - baseline["ermse"]) / cut,
            f1_loss=baseline["f1"] - m["f1"],
            mean_shift=np.abs(p["mean"] - clean["mean"]).mean() / cut,
            prob_shift=np.abs(p["prob"] - clean["prob"]).mean(),
            u_shift=np.abs(p["u"] - clean["u"]).mean() / cut,
        )


def score_periods(p, y, cut, decision, clock, key):
    blocks = np.array_split(np.unique(clock), 3)
    for name, block in zip(("early", "middle", "late"), blocks):
        keep = (clock >= block[0]) & (clock <= block[-1])
        yield dict(
            **key,
            period=name,
            start=str(block[0]),
            end=str(block[-1]),
            n_times=len(block),
            **metrics({k: v[keep] for k, v in p.items()}, y[keep], cut, decision),
        )


def trace_statistics(paths, key):
    lengths = np.linalg.norm(paths, axis=-1)
    for j in range(7):
        h = paths[:, j, 0]
        yield dict(
            **key,
            step=j + 1,
            norm_median=np.median(lengths[:, j]),
            norm_q95=np.quantile(lengths[:, j], 0.95),
            norm_max=lengths[:, j].max(),
            h_q05=np.quantile(h, 0.05),
            h_q95=np.quantile(h, 0.95),
            saturated=np.mean(np.abs(np.tanh(h)) >= 0.95),
        )


@torch.inference_mode()
def run(out, destination):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    destination.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("matrices", "perturbations", "time_blocks", "trajectories")}
    max_error = {k: 0.0 for k in ("mean", "prob", "u")}
    for dataset in CFG["datasets"]:
        panel = Panel(DATA, dataset, CFG)
        for seed, arm in itertools.product(CFG["seeds"], ARMS):
            key = dict(dataset=dataset, seed=seed, arm=arm)
            folder = out / dataset / arm / str(seed)
            fit = json.loads((folder / "fit.json").read_text())
            assert all(fit[k] == v for k, v in key.items())
            assert sha(folder / "best.pt") == fit["sha256"]
            state = torch.load(folder / "best.pt", weights_only=True)
            model = Forecast(panel, arm, CFG).cuda().eval()
            model.load_state_dict(state["weights"])
            mat = audit_matrix(model.observer.matrix())
            if arm == "P":
                assert 0.1 < mat["radius"] < 0.96 and np.isclose(mat["radius"], mat["gain1"])
            tables["matrices"].append(
                dict(**key, **mat, epoch=state["epoch"], sha256=fit["sha256"])
            )
            ids, y, path, preds = predict_batches(panel, model)
            decision = state["decision"]
            assert decision == fit["validation"]["decision"]
            with np.load(folder / "test.npz") as saved:
                np.testing.assert_array_equal(ids, saved["id"])
                np.testing.assert_array_equal(y, saved["y"])
                for k, v in preds["clean"].items():
                    np.testing.assert_allclose(v, saved[k], rtol=3e-6, atol=1e-7)
                    max_error[k] = max(max_error[k], float(np.abs(v - saved[k]).max()))
                original = score(saved, panel.cut, decision)
                check = metrics(preds["clean"], y, panel.cut, decision)
                np.testing.assert_allclose(
                    [check["ermse"], check["f1"]], [original["extreme_rmse"], original["f1"]]
                )
            clock = panel.arr["times"][ids // panel.y.shape[1]].astype("datetime64[m]")
            tables["perturbations"].extend(score_scenarios(preds, y, panel.cut, decision, key))
            tables["time_blocks"].extend(
                score_periods(preds["clean"], y, panel.cut, decision, clock, key)
            )
            tables["trajectories"].extend(trace_statistics(path, key))
            print(dataset, seed, arm, flush=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(destination / f"{name}.csv", index=False)
    pd.json_normalize(
        dict(
            models=len(tables["matrices"]),
            max_absolute_difference_vs_archive=max_error,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
        )
    ).to_csv(destination / "verification.csv", index=False)
