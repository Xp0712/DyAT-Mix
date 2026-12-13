import math

import torch
from torch import nn
from torch.nn import functional as F


def bernstein(levels, degree=12):
    return torch.stack(
        [
            math.comb(degree, k) * levels**k * (1 - levels) ** (degree - k)
            for k in range(degree + 1)
        ],
        dim=0,
    )


class BQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 48), nn.Softplus(), nn.Linear(48, 32), nn.Softplus(), nn.Linear(32, 13)
        )
        self.register_buffer("levels", torch.arange(1, 100) / 100)
        self.register_buffer("basis", bernstein(self.levels))
        self.register_buffer("upper", torch.ones(13, 13).triu())

    def coefficients(self, x):
        return F.softplus(self.net(x) - 3) @ self.upper

    def loss(self, x, y):
        delta = y[:, None] - self.coefficients(x) @ self.basis
        return torch.maximum(self.levels * delta, (self.levels - 1) * delta).mean()

    def predict(self, x):
        coeff = self.coefficients(x)
        return {"point": coeff.mean(1), "coeff": coeff}
