"""Fit baseline adaptations on the shared validation and test populations."""

import json
import random

import numpy as np
import torch
from scipy.stats import poisson

from experiment.config import CFG
from experiment.inputs import baseline_inputs, load_panel
from experiment.threshold.training import save
from models import (
    neural_fit as literature,
)
from models import (
    public_batches as run_public,
)
from models import (
    station_batches as run_stations,
)
from models.climatology import model as climatology
from models.dcnn import model as dcnn
from models.demm_fixed import model as demm_fixed
from models.det.fit import learned_det
from models.ding.model import DingStation, ding_evl
from models.hurdle import model as hurdle
from models.persistence import model as persistence
from models.scoring import evaluate, select_threshold
from models.station_batches import batches as station_batches
from models.station_batches import station_history, station_tensors
from models.station_model import initial_bias
from models.tail_fit import fit_tail
from models.vandal.model import VandalStation
from models.zero import model as zero

ROLES = ("select", "test")
RULE_MODELS = {
    "zero": zero.predict,
    "persistence": persistence.predict,
    "climatology": climatology.predict,
}
RULES = tuple(RULE_MODELS)
STATION_MODELS = {"demm_fixed": demm_fixed.build, "dcnn": dcnn.build, "hurdle": hurdle.build}
NATIVE = ("demm_fixed", "hurdle", "dcnn", "ding", "vandal")
PUBLISHED = ("deepar", "det", "zidf", "bqn", "eqrn", "gbex")


class Population:
    def __init__(self, ds, neural):
        self.ds = ds
        self.station = ds == "stations_local"
        self.arr, self.meta = load_panel(ds)
        self.cut = self.meta["target_threshold"]
        self.a = baseline_inputs(self.arr, ds, self.cut)
        self.a["select"] = self.a["val"]
        self.row_ids = {k: self.arr["val" if k == "select" else k] for k in ("train", *ROLES)}
        self.grid = self.arr.get("sample_grid", np.zeros((1, 2), np.float32))
        self.y = self.arr["y"].ravel()[self.a["source_indices"]]
        tr = self.y[self.a["train"]]
        np.testing.assert_allclose(self.cut, np.quantile(tr[tr > 0], 0.9))
        self.prevalence = float((tr > self.cut).mean())
        self.batch_size = CFG["batch_size"][ds]
        if not neural:
            return
        self.data = (
            station_tensors(self.arr, self.meta, "cuda")
            if self.station
            else run_public.tensor_data(self.arr, "cuda")
        )
        self.logs = {}

    def batches(self, indices, shuffle=False):
        if self.station:
            for x, y, i in station_batches(self.data, indices, self.batch_size, "cuda", shuffle):
                yield x, y, i, station_history(self.data, i)
        else:
            yield from run_public.batches(self.data, indices, self.batch_size, "cuda", shuffle)


def rule(data, name):
    a = data.a
    train = a["train"]
    values = data.y[train]
    names = a["series"]
    tr_names = names[train]
    overall = (values.mean(), (values > data.cut).mean())
    groups = {
        s: (values[tr_names == s].mean(), (values[tr_names == s] > data.cut).mean())
        for s in np.unique(tr_names)
    }
    result = {}
    for role in ROLES:
        ids = a[role]
        mean, rate = np.array([groups.get(s, overall) for s in names[ids]]).T
        result[role] = RULE_MODELS[name](data, ids, mean, rate)
    return result


def native_predictions(model, panel, ids):
    if panel.station:
        point, probs, logs, event = run_stations.prediction(
            model, panel.data, ids, panel.batch_size, panel.cut, "cuda", return_aux=True
        )
    else:
        point, probs, logs, event, _ = run_public.prediction(
            model, panel.data, ids, panel.batch_size, panel.cut, "cuda"
        )
    mask = np.isfinite(panel.arr["y"][ids]).reshape(-1)
    if logs is not None and np.array_equal(ids, panel.row_ids["test"]):
        panel.logs["test"] = float(-logs.reshape(-1)[mask].mean())
    if model.mode == "dcnn":
        score = point
    elif model.mode == "ding":
        score = event
    else:
        score = probs[..., 2]
    return point.reshape(-1)[mask], score.reshape(-1)[mask]


def native(data, name, seed, folder, epochs=48):
    panel = data
    tr = data.y[data.a["train"]]
    bias = (
        [float(tr.mean()), float(np.log(panel.prevalence / (1 - panel.prevalence)))]
        if name == "ding"
        else initial_bias(tr, panel.cut, name)
    )
    if name == "vandal":
        model = VandalStation(panel.grid, 30, bias, mc_seed=20261111 + seed)
    elif name == "ding":
        model = DingStation(30, bias)
    else:
        model = STATION_MODELS[name](panel.grid, bias)
    model = model.cuda()
    if not panel.station:
        run_public.reserve_mc_noise(model, len(data.arr["y"]), "cuda:0")
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best = np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, idx, local in panel.batches(data.row_ids["train"], True):
            anchor = torch.full((len(x),), panel.cut, device="cuda")
            p = model(x, anchor, local)
            valid = torch.isfinite(y)
            if name == "dcnn":
                point, nll = p, 0.0
            elif name == "ding":
                point = p[..., 0]
                nll = ding_evl(p[..., 1][valid], y[valid] > panel.cut, panel.prevalence)
            else:
                law = model.distribution(p, anchor)
                point, nll = law.mean(), -law.log_prob(y)[valid].mean()
            rmse = ((point[valid] - y[valid]).square().mean() + 1e-12).sqrt()
            loss = rmse if name == "dcnn" else 0.1 * nll + 0.9 * rmse
            if name == "vandal":
                loss = loss + 0.01 * model.regularisation()
            if not torch.isfinite(loss):
                raise FloatingPointError((name, epoch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        v, s = native_predictions(model, panel, data.row_ids["select"])
        y = data.y[data.a["select"]]
        metrics = evaluate(y, v, s, data.cut, select_threshold(y, s, data.cut))
        criterion = metrics["extreme_rmse"] / data.cut + 1 - metrics["f1"]
        if criterion < best - 1e-8:
            best, chosen = criterion, epoch
            torch.save(model.state_dict(), folder / "best.pt")
        if epoch - chosen >= 10:
            break
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    return {r: native_predictions(model, panel, data.row_ids[r]) for r in ROLES}, dict(
        epoch=chosen, epochs_run=epoch
    )


def literature_fit(data, name, seed, folder):
    a = data.a
    x = np.column_stack([a["history"], a["mask"], a["features"][:, -6:]]).astype("f")
    ev = np.concatenate([a[r] for r in ROLES])
    sp = dict(train=a["train"], val=a["select"], test=ev, times=a["times"])
    y = data.y.copy()
    y[a["test"]] = np.nan
    if name == "det":
        p, info = learned_det(x, y, sp, data.cut, seed, folder)
        s = p["event"]
        from scipy.special import gammaln, logsumexp

        offset = len(a["val"])
        mu = p["point"][offset:] / data.cut
        phi = p["phi"][offset:]
        rho = p["rho"]
        obs = data.y[a["test"]] / data.cut
        ll = []
        for start in range(0, len(obs), 512):
            sl = slice(start, start + 512)
            rate = mu[sl] ** (2 - rho) / ((2 - rho) * phi[sl])
            scale = phi[sl] * (rho - 1) * mu[sl] ** (rho - 1)
            value = np.maximum(obs[sl], 1e-15)
            mode = np.maximum(1, np.rint(value ** (2 - rho) / ((2 - rho) * phi[sl])))
            span = max(64, int(np.ceil(14 * np.sqrt(mode.max() + 1))))
            j = mode[:, None] + np.arange(-span, span + 1)
            k = np.maximum(j, 1)
            shape = k * (2 - rho) / (rho - 1)
            terms = (
                poisson.logpmf(k, rate[:, None])
                + (shape - 1) * np.log(value[:, None])
                - value[:, None] / scale[:, None]
                - shape * np.log(scale[:, None])
                - gammaln(shape)
            )
            ll.append(
                np.where(
                    obs[sl] > 0,
                    logsumexp(np.where(j >= 1, terms, -np.inf), axis=1) - np.log(data.cut),
                    -rate,
                )
            )
        data.logs["test"] = float(-np.concatenate(ll).mean())
    elif name in ("eqrn", "gbex"):
        p, info = fit_tail(name, x, y, sp, data.cut, seed, folder, literature.LEVELS)
        s = p["probs"][:, 2]
    else:
        p, info = literature.fit_neural(name, data.ds, x, y, sp, data.cut, seed, folder)
        literature.distribution(name, data.ds, p, data.cut)
        s = p["point"] if name == "zidf" else p["probs"][:, 2]
    if name == "deepar":
        from scipy.stats import nbinom, norm

        a1, b1 = p["param1"], p["param2"]
        yy = data.y[ev]
        ll = (
            nbinom.logpmf(yy, b1, b1 / (a1 + b1))
            if data.ds == "hourly_users"
            else np.where(
                yy == 0,
                norm.logcdf(-a1 / b1),
                norm.logpdf(yy / data.cut, a1, b1) - np.log(data.cut),
            )
        )
        data.logs["test"] = float(-ll[len(data.a["select"]) :].mean())
    lengths = np.cumsum([len(a[r]) for r in ROLES])[:-1]
    return dict(zip(ROLES, zip(np.split(p["point"], lengths), np.split(s, lengths)))), info


def fit_all(out, datasets, arms, seeds):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    rows = []
    for ds in datasets:
        data = Population(ds, any(a in NATIVE for a in arms))
        for arm in arms:
            runs = seeds[:1] if arm in RULES else seeds
            for seed in runs:
                folder = out / ds / arm / ("rule" if arm in RULES else str(seed))
                folder.mkdir(parents=True, exist_ok=True)
                receipt = folder / "result.json"
                if not receipt.exists():
                    random.seed(seed)
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    data.logs = {}
                    info = {}
                    if arm in RULES:
                        pred = rule(data, arm)
                    elif arm in NATIVE:
                        pred, info = native(data, arm, seed, folder)
                    else:
                        pred, info = literature_fit(data, arm, seed, folder)
                    decision = select_threshold(data.y[data.a["val"]], pred["select"][1], data.cut)
                    point, risk = pred["test"]
                    y = data.y[data.a["test"]]
                    metrics = evaluate(y, point, risk, data.cut, decision)
                    kind = (
                        "point_score"
                        if arm in ("zero", "persistence", "dcnn", "zidf")
                        else "event_probability"
                    )
                    if kind == "event_probability" and ((risk < -1e-8) | (risk > 1 + 1e-8)).any():
                        raise RuntimeError("Invalid baseline probability")
                    np.savez_compressed(
                        folder / "test.npz",
                        id=data.a["source_indices"][data.a["test"]],
                        y=y,
                        mean=point,
                        score=risk,
                    )
                    row = dict(
                        dataset=ds,
                        arm=arm,
                        seed=seed,
                        cut=data.cut,
                        deterministic=arm in RULES,
                        score_type=kind,
                        nll=data.logs.get("test"),
                        training=info,
                        **metrics,
                    )
                    save(receipt, row)
                rec = json.loads(receipt.read_text(encoding="utf8"))
                rows.extend([{**rec, "seed": s} for s in seeds] if arm in RULES else [rec])
                print("baseline", ds, arm, seed, flush=True)
    return rows
