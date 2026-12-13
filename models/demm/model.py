"""Zero atom, truncated lognormal body and generalized Pareto excesses."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Distribution:
    def __init__(self, u, p0, body_mass, mu, width, shape, scale):
        self.u, self.p0, self.body_mass, self.mu, self.width, self.shape, self.scale = (
            x.double() for x in (u, p0, body_mass, mu, width, shape, scale)
        )

    def z(self, y):
        return (y.clamp_min(1e-30).log() - self.mu) / self.width

    def log_survival_excess(self, y):
        t = (y - self.u).clamp_min(0) / self.scale
        small = self.shape.abs() < 1e-6
        divisor = torch.where(small, 1.0, self.shape)
        regular = -torch.log1p((self.shape * t).clamp_min(-1 + 1e-15)) / divisor
        return torch.where(
            1 + self.shape * t <= 0,
            -torch.inf,
            torch.where(small, -t * (1 - self.shape * t / 2), regular),
        )

    def log_prob(self, target):
        y = target.double().nan_to_num()
        z = self.z(y)
        log_body = (
            self.body_mass.log()
            - y.clamp_min(1e-30).log()
            - self.width.log()
            - 0.5 * (math.log(2 * math.pi) + z.square())
            - torch.special.log_ndtr(self.z(self.u))
        )
        log_tail = (
            torch.log1p(-self.body_mass)
            - self.scale.log()
            + (1 + self.shape) * self.log_survival_excess(y)
        )
        return torch.where(
            y == 0,
            self.p0.log(),
            torch.log1p(-self.p0) + torch.where(y > self.u, log_tail, log_body),
        )

    def exceedance(self, cut):
        c = torch.as_tensor(cut, dtype=self.u.dtype, device=self.u.device)
        log_ratio = (
            torch.special.log_ndtr(self.z(c)) - torch.special.log_ndtr(self.z(self.u))
        ).clamp_max(0.0)
        upper = (1 - self.body_mass) * self.log_survival_excess(c).exp()
        lower = (1 - self.body_mass) - self.body_mass * log_ratio.expm1()
        return (1 - self.p0) * torch.where(c > self.u, upper, lower)

    def mean(self):
        z = self.z(self.u)
        log_body_mean = (
            self.mu
            + self.width.square() / 2
            + torch.special.log_ndtr(z - self.width)
            - torch.special.log_ndtr(z)
        )
        tail_mean = self.u + self.scale / (1 - self.shape)
        return (1 - self.p0) * (
            self.body_mass * log_body_mean.exp() + (1 - self.body_mass) * tail_mean
        )


class DEMM(nn.Module):
    def __init__(self, grid, train_y, cut):
        super().__init__()
        self.register_buffer("grid", torch.as_tensor(grid).reshape(1, -1, 1, 2))
        width = 30
        layers = []
        for channels, kernel in [(2, 3), (width, 3), (width, 3), (width, 1)]:
            pad = kernel // 2
            layers.extend([nn.Conv3d(channels, width, kernel, padding=(0, pad, pad)), nn.ReLU()])
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(width + 15, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 6),
        )
        valid = train_y[np.isfinite(train_y)]
        pos = valid[valid > 0]
        p0, pb = np.clip([(valid == 0).mean(), (pos <= cut).mean()], 0.01, 0.99)
        sc = max(1.0, 0.9 * np.mean(pos[pos > cut] - cut))
        bias = [
            np.log(p0 / (1 - p0)),
            np.log(pb / (1 - pb)),
            np.log(pos).mean(),
            np.log(max(0.1, np.log(pos).std())),
            np.log1p(0.1 * 10000 / sc),
            np.log(sc),
        ]
        with torch.no_grad():
            self.head[-1].weight.normal_(0, 0.005)
            self.head[-1].bias.copy_(torch.as_tensor(bias))

    def forward(self, raster, local, u):
        encoded = self.encoder(raster).squeeze(2)
        samples = F.grid_sample(
            encoded, self.grid.expand(len(raster), -1, -1, -1), align_corners=True
        )
        features = torch.cat(
            (samples.squeeze(-1).transpose(1, 2), local.flatten(-2), torch.log1p(u)[..., None]), -1
        )
        a, b, mu, logs, h, logscale = self.head(features).double().unbind(-1)
        scale = logscale.clamp(-20, 10).exp()
        base = h.clamp(-20, 20).expm1() * scale / 10000.05
        upper = 0.95 - F.softplus(0.95 - base, beta=10.0)
        shape = torch.lerp(base, upper, (base / 0.95).clamp(0, 1))
        return Distribution(
            u,
            a.sigmoid().clamp(1e-12, 1 - 1e-12),
            b.sigmoid().clamp(1e-12, 1 - 1e-12),
            mu,
            logs.clamp(-20, 10).exp(),
            shape,
            scale,
        )
