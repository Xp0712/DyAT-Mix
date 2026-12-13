"""Supplementary transitions and single-step interventions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiment.threshold.model import Forecast

EXTRA = ("free_nogate", "contractive_nogate", "ema", "scalar", "diagonal")
REAL_ARMS = ("P", "P_free", "recurrent_threshold", "DEMM", "loss_only", "P_static", *EXTRA)
SIM_ARMS = ("P", "P_free", "P_static", "loss_only", "recurrent_threshold", "ema", "scalar", "diagonal")


def evidence(model, local, anchor, tau):
    mask = local[..., 1] > 0.5
    norm = model.norm
    raw = (local[..., 0] * norm["log1p_std"] + norm["log1p_mean"]).expm1().clamp_min(0)
    level = torch.log1p(raw / model.cut) * mask
    positive = mask & (level > 1e-7)
    u = anchor[:, None].expand_as(level[..., 0])
    score = positive * (torch.sigmoid((level - torch.log1p(u / model.cut)[..., None]) / 0.2)
                        - (1 - tau[:, None, None]))
    pair = mask & torch.cat((mask[..., :1], mask[..., :-1]), -1)
    trend = pair * level.diff(prepend=level[..., :1]).tanh()
    return level, mask, score, trend, positive.sum(-1)


class ReducedObserver(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        dim = 2 if kind == "diagonal" else 1
        if kind != "ema":
            self.persistence = nn.Parameter(torch.full((dim,), math.log(0.68 / 0.18)))
            self.response = nn.Parameter(torch.tensor([0.15, 0.10, 0.0]))
        if dim == 2:
            # A common bounded readout lets both uncoupled coordinates contribute.
            self.angle = nn.Parameter(torch.tensor(math.pi / 4))

    def matrix(self):
        return torch.diag(0.10 + 0.86 * self.persistence.sigmoid())

    def inputs(self, score, trend, mask):
        if self.kind == "ema":
            return (0.22 * score)[..., None]
        a, b, d = self.response
        if self.kind == "diagonal":
            return torch.stack((a * score + d * mask, b * trend), -1)
        return (a * score + b * trend + d * mask)[..., None]

    def read(self, state):
        if self.kind == "diagonal":
            return state @ torch.stack((self.angle.cos(), self.angle.sin()))
        return state[..., 0]


class ExtendedForecast(Forecast):
    def __init__(self, panel, arm, cfg):
        super().__init__(panel, "P_free" if arm == "free_nogate" else "P", cfg)
        self.arm = arm
        if arm in ("ema", "scalar", "diagonal"):
            self.observer = ReducedObserver(arm)

    def threshold(self, local, anchor, tau):
        return trace(self, local, anchor, tau)[1]


def build(panel, arm, cfg):
    return (ExtendedForecast if arm in EXTRA else Forecast)(panel, arm, cfg)


def trace(model, local, anchor, tau, impulse=None):
    """RNN impulses enter the input affine term before the tanh update."""
    if not hasattr(model, "observer") and not hasattr(model, "recurrent"):
        return None, model.threshold(local, anchor, tau)
    level, mask, score, trend, n = evidence(model, local, anchor, tau)
    if hasattr(model, "recurrent"):
        net = model.recurrent
        drives = F.linear(torch.stack((level, mask.float()), -1), net.weight_ih_l0, net.bias_ih_l0)
        matrix = net.weight_hh_l0
    else:
        obs = model.observer
        if isinstance(obs, ReducedObserver):
            drives = obs.inputs(score, trend, mask)
            matrix = drives.new_tensor([[0.78]]) if model.arm == "ema" else obs.matrix()
        else:
            a, b, d = obs.response
            drives = torch.stack((a * score + d * mask, b * trend), -1)
            matrix = obs.matrix()
    state = torch.zeros_like(drives[..., 0, :])
    for j, drive in enumerate(drives.unbind(-2)):
        if impulse is not None and j == impulse[0]:
            drive = drive + drive.new_tensor(impulse[1])
        state = state @ matrix.T + drive
        if hasattr(model, "recurrent"):
            state = (state + net.bias_hh_l0).tanh()
    gate = 1 if model.arm.endswith("_nogate") else n / (n + 3)
    position = state[..., 0]
    if not hasattr(model, "recurrent"):
        if isinstance(model.observer, ReducedObserver):
            position = model.observer.read(state)
        position = position.tanh()
    return state, anchor[:, None] * (math.log(model.bound) * gate * position).exp()
