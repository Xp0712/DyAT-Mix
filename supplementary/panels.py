"""Known-splice simulation and sensor-consistent history corruption."""

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri

from experiment.threshold.data import Panel

DOSES = {"gaussian": (.05, .10, .20, .30, .50), "random_missing": (.1, .2, .3, .5),
         "block_missing": (1, 3, 5), "outlier": (2, 3, 5)}


def simulated_segment(kind, length, center, rng):
    t = np.arange(length)
    signal = {"fixed": np.zeros(length), "slow": np.sin(2 * np.pi * t / 360),
              "step": np.where((t // 120) % 2 == 0, -1., 1.)}[kind]
    truth = center * np.exp(.12 * signal)
    # Distribution below the splice supplies a noisy observable cue about the regime.
    loc = np.log(center * .46) + .48 * signal
    scale = .32
    body = np.exp(loc + scale * ndtri(rng.uniform(1e-10, 1, length) *
                                      ndtr((np.log(truth) - loc) / scale)))
    excess = 0.4 * center * (rng.pareto(1 / .15, length) / .15)
    values = np.where(rng.random(length) < .9, body, truth + excess)
    zero = rng.random(length) < .42
    # A positive at least once per seven observations makes the designed +/-0.12
    # log-change reachable even at the smallest nonzero evidence gate.
    for i in range(6, length):
        if zero[i-6:i+1].all():
            zero[i] = False
    values[zero] = 0
    return values.astype("float32"), truth, t


class SimPanel(Panel):
    def __init__(self, kind, cfg, small=False):
        self.dataset, self.station = "sim_" + kind, False
        self.cfg = {**cfg, "batch_size": {self.dataset: 256 if small else 512}}
        self.grid = np.zeros((1, 2), np.float32)
        self.arr, targets, histories, boundaries, steps = {}, [], [], [], []
        for i, (split, size) in enumerate(zip(("train", "val", "test"),
                                              (520, 320, 360) if small else (12000, 3000, 3600))):
            rng = np.random.default_rng(86130 + i)
            y, u, t = simulated_segment(kind, size + 7, 10. if i == 0 else self.cut, rng)
            lag = np.lib.stride_tricks.sliding_window_view(y[:-1], 7)
            y = y[7:]
            if i == 0:
                positive = y[y > 0]
                self.cut = float(np.quantile(positive, .9))
                self.rate = float(np.mean(y > self.cut))
                q = np.quantile(positive, np.linspace(.5, .95, 1001)).astype("float32")
                self.quantiles = torch.as_tensor(q, device="cuda")
                log = np.log1p(lag)
                mu, sd = float(log.mean()), float(log.std())
                self.meta = {"normalization": {"log1p_mean": mu, "log1p_std": sd}}
            offset = sum(map(len, targets))
            self.arr[split] = np.arange(offset, offset + size)
            histories.append(lag)
            targets.append(y)
            boundaries.append(u[7:])
            steps.append(t[7:])
        self.arr["y"] = np.concatenate(targets)
        self.arr["times"] = np.arange(len(self.arr["y"]))
        self.true_u, self.step = np.concatenate(boundaries), np.concatenate(steps)
        self.arr["history"] = np.concatenate(histories)
        z = (np.log1p(self.arr["history"]) - mu) / sd
        self.local = torch.as_tensor(np.stack((z, np.ones_like(z)), -1), device="cuda")
        self.y = torch.as_tensor(self.arr["y"][:, None], device="cuda")
        ids = self.arr["test"]
        n = (self.arr["history"][ids] > 0).sum(-1)
        assert np.all(np.abs(np.log(self.true_u[ids] / self.cut)) <= np.log(2) * n / (n + 3))

    def noisy_test_history(self, dose, rep):
        # The same sensor reading reappears in up to seven consecutive forecasts.
        ids = self.arr["test"]
        histories = self.arr["history"][ids]
        values = np.concatenate((histories[0, :-1], histories[:, -1]))
        rng = np.random.default_rng(42671 + rep)
        observed = values * np.maximum(0, 1 + dose * rng.normal(size=len(values)))
        windows = np.lib.stride_tricks.sliding_window_view(observed, 7)
        norm = self.meta["normalization"]
        z = (np.log1p(windows) - norm["log1p_mean"]) / norm["log1p_std"]
        encoded = np.stack((z, np.ones_like(z)), -1).astype("float32")
        return torch.as_tensor(encoded, device=self.local.device)


def station_projection(panel):
    folder = panel.data_root / panel.dataset
    sites = pd.read_csv(folder / "stations.csv")
    gx, gy = (pd.read_csv(folder / f"grid_{c}.csv").iloc[:, 0] for c in ("lon", "lat"))
    xx, yy = np.meshgrid(gx, gy)
    scale = np.cos(np.deg2rad(sites.lat.mean()))
    tree = cKDTree(np.column_stack((sites.lon * scale, sites.lat)))
    ids = tree.query(np.column_stack((xx.ravel() * scale, yy.ravel())))[1]
    return torch.as_tensor(ids.reshape(xx.shape), device="cuda")


def raster_from(local, mapping):
    if mapping is None:
        return local[:, 0].transpose(1, 2)[:, :, :, None, None]
    return local[:, mapping].permute(0, 4, 3, 1, 2).contiguous()


def corrupt(local, norm, kind, dose, rep, first_id):
    # The protocol fixes evaluation order/batch sizes. Streams depend on batch ID,
    # family and replicate only, so all models, routes, doses and seeds are paired.
    families = [*DOSES, "position"]
    seed = 30000017 * (1 + families.index(kind)) + 104729 * rep + 37 * first_id
    rng = torch.Generator(device=local.device).manual_seed(seed)
    z, mask = local[..., 0], local[..., 1] > .5
    log = z * norm["log1p_std"] + norm["log1p_mean"]
    positive = mask & (log > 1e-6)
    opts = dict(generator=rng, device=z.device)
    if kind == "random_missing":
        keep = torch.rand(z.shape, **opts) >= dose
    elif kind == "block_missing":
        start = (torch.rand(z.shape[:-1], **opts) * (8 - dose)).long()[..., None]
        t = torch.arange(7, device=z.device)
        keep = (t < start) | (t >= start + dose)
    else:
        if kind == "gaussian":
            factor = (1 + dose * torch.randn(z.shape, **opts)).clamp_min(0)
        else:
            if kind == "position":
                selected = torch.arange(7, device=z.device) == dose
            else:
                pos = torch.rand(z.shape, **opts).masked_fill(~positive, -1).argmax(-1)
                selected = torch.arange(7, device=z.device) == pos[..., None]
            factor = torch.where(selected, 1.25 if kind == "position" else float(dose), 1.)
        changed = (torch.log1p(log.clamp_min(0).expm1() * factor) - norm["log1p_mean"]) / norm["log1p_std"]
        return torch.stack((torch.where(positive & (factor != 1), changed, z), local[..., 1]), -1)
    return local * keep[..., None]
