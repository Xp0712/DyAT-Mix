import torch
from torch import nn

from models.attention import AttentionForecast


class LearnedDET(AttentionForecast):
    def __init__(self, zero_rate, noise_sd):
        super().__init__(True, zero_rate, noise_sd)
        self.head = TwinHead()
        self.logit_power = nn.Parameter(torch.zeros(()))
        self.register_buffer("offsets", torch.arange(-32, 33))

    def params(self, x, perturb=False):
        mu, phi = self.forward(x, perturb).unbind(1)
        return mu + 0.0001, phi + 0.05, 1.1 + 0.8 * self.logit_power.sigmoid()

    def loss(self, x, y):
        mu, phi, p = self.params(x, self.training)
        z = (
            torch.where(y == 0, (torch.randn_like(y) * self.noise_sd).clamp_min(0), y)
            if self.training
            else y
        )
        lam = mu ** (2 - p) / ((2 - p) * phi)
        theta = phi * (p - 1) * mu ** (p - 1)
        a = (2 - p) / (p - 1)
        safe = z.clamp_min(1e-12)
        center = (
            (safe.detach() ** (2 - p.detach()) / ((2 - p.detach()) * phi.detach()))
            .round()
            .clamp_min(1)
        )
        j = center[:, None] + self.offsets
        n = j.clamp_min(1)
        shape = n * a
        log_sum = n * lam.log()[:, None] - torch.lgamma(n + 1) + (shape - 1) * safe.log()[:, None]
        log_sum = log_sum - shape * theta.log()[:, None] - torch.lgamma(shape)
        density = log_sum.masked_fill(j < 1, -torch.inf).logsumexp(1) - safe / theta - lam
        return -(torch.where(y == 0, self.alpha, 1.0) * torch.where(z == 0, -lam, density)).mean()


class TwinHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))
        self.phi = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, h):
        return torch.cat((self.mu(h), self.phi(h)), 1)
