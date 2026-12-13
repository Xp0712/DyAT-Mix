"""DEMM with a geographic raster backbone and original gauge targets."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .distributions import Mixture, constrain


class StationModel(nn.Module):
    def __init__(self, sample_grid, mode="demm", hidden=30, init_values=None, own_history=False):
        super().__init__()
        self.mode = mode
        self.own_history = own_history
        self.register_buffer("sample_grid", torch.tensor(sample_grid).reshape(1, -1, 1, 2))
        self.encoder = nn.Sequential(
            nn.Conv3d(2, hidden, 3, padding=(0, 1, 1)),
            nn.ReLU(),
            nn.Conv3d(hidden, hidden, 3, padding=(0, 1, 1)),
            nn.ReLU(),
            nn.Conv3d(hidden, hidden, 3, padding=(0, 1, 1)),
            nn.ReLU(),
            nn.Conv3d(hidden, hidden, 1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden + (mode == "demm") + 14 * own_history, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, 1 if mode == "dcnn" else 6, 1),
        )
        nn.init.normal_(self.head[-1].weight, std=0.005)
        if init_values is not None:
            with torch.no_grad():
                self.head[-1].bias.copy_(torch.tensor(init_values, dtype=torch.float32))

    def forward(self, x, u, local_history=None):
        z = self.encoder(x).squeeze(2)
        if self.own_history:
            if local_history is None:
                raise ValueError("Every station requires its own seven-step history.")
            z = F.grid_sample(z, self.sample_grid.expand(len(x), -1, -1, -1), align_corners=True)
            z = torch.cat((z, local_history.permute(0, 2, 1).unsqueeze(-1)), 1)
        if self.mode == "demm":
            z = torch.cat((z, torch.log1p(u[:, None, None, None]).expand(-1, 1, *z.shape[-2:])), 1)
        raw = self.head(z)
        if not self.own_history:
            raw = F.grid_sample(
                raw, self.sample_grid.expand(len(x), -1, -1, -1), align_corners=True
            )
        raw = raw.squeeze(-1).permute(0, 2, 1)
        if self.mode == "dcnn":
            return F.softplus(raw[..., 0])
        return constrain(raw, ymax=10000.0)

    def distribution(self, p, u):
        return Mixture(p, u[:, None], hurdle=self.mode == "hurdle")


def initial_bias(y, threshold, mode):
    vals = y[np.isfinite(y)]
    pos = vals[vals > 0]
    if mode == "dcnn":
        return [float(np.log(np.expm1(min(vals.mean(), 50))))]
    p0 = np.clip(np.mean(vals == 0), 0.01, 0.99)
    pm = np.clip(np.mean(pos <= threshold), 0.01, 0.99)
    logpos = np.log(pos)
    scale = max(float(np.mean(pos[pos > threshold] - threshold)) * 0.9, 1.0)
    return [
        math.log(p0 / (1 - p0)),
        math.log(pm / (1 - pm)),
        float(logpos.mean()),
        math.log(max(float(logpos.std()), 0.1)),
        math.log1p(0.1 * 10000 / scale),
        math.log(scale),
    ]
