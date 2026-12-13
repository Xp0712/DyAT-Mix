import math

import torch
from torch import nn
from torch.nn import functional as F


class DeepAR(nn.Module):
    """One-step conditional likelihood pooled across series, with teacher-forced lag inputs."""

    def __init__(self, count, scale):
        super().__init__()
        self.count, self.scale = count, scale
        self.lstm = nn.LSTM(8, 16, batch_first=True)
        self.head = nn.Linear(16, 2)

    def parameters_at(self, x):
        sequence = torch.cat(
            (x[:, :7, None], x[:, 7:14, None], x[:, None, 14:].expand(-1, 7, -1)), 2
        )
        a, b = self.head(self.lstm(sequence)[0][:, -1]).unbind(1)
        if self.count:
            return F.softplus(a) * self.scale + 1e-4, F.softplus(b) + 1e-3
        return a, F.softplus(b) + 1e-3

    def loss(self, x, y):
        a, b = self.parameters_at(x)
        if self.count:
            obs = (y * self.scale).round()
            return (
                -torch.distributions.NegativeBinomial(b, logits=a.log() - b.log())
                .log_prob(obs)
                .mean()
            )
        z = (y - a) / b
        log_pdf = -0.5 * z.square() - b.log() - 0.5 * math.log(2 * math.pi)
        return -torch.where(y == 0, torch.special.log_ndtr(-a / b), log_pdf).mean()

    def predict(self, x):
        a, b = self.parameters_at(x)
        if self.count:
            point = a / self.scale
        else:
            point = a * torch.special.ndtr(a / b) + b * torch.exp(-0.5 * (a / b) ** 2) / math.sqrt(
                2 * math.pi
            )
        return {"point": point, "param1": a, "param2": b}
