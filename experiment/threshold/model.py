"""Two-state damped threshold observer and P controls."""

import math

import torch
from torch import nn

from models.demm.model import DEMM


class ThresholdObserver(nn.Module):
    def __init__(self, free=False):
        super().__init__()
        self.free = free
        self.response = nn.Parameter(torch.tensor([0.15, 0.10, 0.0]))
        if free:
            rho, omega = 0.78, 0.32
            self.transition = nn.Parameter(
                rho
                * torch.tensor(
                    [[math.cos(omega), math.sin(omega)], [-math.sin(omega), math.cos(omega)]]
                )
            )
        else:
            self.persistence = nn.Parameter(torch.tensor(math.log((0.78 - 0.10) / (0.96 - 0.78))))
            self.phase = nn.Parameter(torch.tensor(math.log((0.32 - 0.03) / (0.85 - 0.32))))

    def matrix(self):
        if self.free:
            return self.transition
        rho = 0.10 + 0.86 * self.persistence.sigmoid()
        phi = 0.03 + 0.82 * self.phase.sigmoid()
        c, s = phi.cos(), phi.sin()
        return rho * torch.stack([torch.stack([c, s]), torch.stack([-s, c])])

    def forward(self, level, mask, anchor, cut, bound, tau):
        positive = mask & (level > 1e-7)
        threshold = torch.log1p(anchor / cut)[..., None]
        pos_score = positive * (torch.sigmoid((level - threshold) / 0.2) - (1 - tau[:, None, None]))
        change = torch.diff(level, dim=-1, prepend=level[..., :1])
        pair = mask & torch.cat((mask[..., :1], mask[..., :-1]), -1)
        a, b, d = self.response
        forcing = torch.stack((a * pos_score + d * mask, b * pair * change.tanh()), -1)
        matrix = self.matrix()
        first_row = matrix.new_tensor([1.0, 0.0])
        weights = [first_row]
        for _ in range(6):
            weights.append(weights[-1] @ matrix)
        position = (forcing * torch.stack(list(reversed(weights)))).sum((-1, -2))
        n = positive.sum(-1)
        return math.log(bound) * position.tanh() * n / (n + 3)


class Forecast(nn.Module):
    def __init__(self, panel, arm, cfg):
        super().__init__()
        if not any(arm in cfg[phase] for phase in ("stage1", "stage2", "sensitivity")):
            raise ValueError(f"Unknown threshold model: {arm}")
        self.arm, self.cut = arm, panel.cut
        self.norm = panel.meta["normalization"]
        self.core = DEMM(panel.grid, panel.arr["y"][panel.arr["train"]], self.cut)
        self.bound = {"P_bound_low": cfg["bounds"][0], "P_bound_high": cfg["bounds"][1]}.get(
            arm, cfg["threshold_bound"]
        )
        if arm.startswith("P") and arm != "P_static":
            self.observer = ThresholdObserver(arm == "P_free")
        if arm == "P_static":
            self.summary_weights = nn.Parameter(torch.zeros(5))
        if arm == "recurrent_threshold":
            self.recurrent = nn.RNN(2, 2, batch_first=True)

    def threshold(self, local, anchor, tau):
        mask = local[..., 1] > 0.5
        norm = self.norm
        raw = (local[..., 0] * norm["log1p_std"] + norm["log1p_mean"]).expm1().clamp_min(0)
        level = torch.log1p(raw / self.cut) * mask
        u = anchor[:, None].expand_as(level[..., 0])
        if hasattr(self, "observer"):
            u = u * self.observer(level, mask, u, self.cut, self.bound, tau).exp()
        if self.arm == "recurrent_threshold":
            tokens = torch.stack((level, mask.float()), -1).reshape(-1, 7, 2)
            state = self.recurrent(tokens)[1][0, :, 0].reshape_as(u)
            n = (mask & (level > 1e-7)).sum(-1)
            u = u * (math.log(self.bound) * state * n / (n + 3)).exp()
        if self.arm == "P_static":
            pos = mask & (level > 1e-7)
            score = pos * (
                torch.sigmoid((level - torch.log1p(u / self.cut)[..., None]) / 0.2)
                - (1 - tau[:, None, None])
            )
            trend = (level[..., 1:] - level[..., :-1]).tanh() * (mask[..., 1:] & mask[..., :-1])
            terms = torch.stack(
                (
                    score.mean(-1),
                    score[..., -1],
                    trend.mean(-1),
                    trend[..., -1],
                    mask.float().mean(-1),
                ),
                -1,
            )
            n = pos.sum(-1)
            u = (
                u
                * (math.log(self.bound) * (terms @ self.summary_weights).tanh() * n / (n + 3)).exp()
            )
        return u

    def forward(self, x, local, anchor, tau, force_fixed=False):
        u = self.threshold(local, anchor, tau)
        if force_fixed:
            u = torch.full_like(u, self.cut)
        return self.core(x, local, u)
