import math

import torch
from torch import nn
from torch.nn import functional as F

from models.distributions import Mixture, constrain


class MCHurdle:
    """Finite posterior predictive mixture, integrated without moment fitting."""

    def __init__(self, params, threshold):
        self.params = params
        self.components = Mixture(params, threshold, hurdle=True)
        self.p0 = self.components.p0.mean(0)
        self.u = torch.as_tensor(threshold, dtype=torch.float64, device=params.device)

    def mean(self):
        return self.components.mean().mean(0)

    def cdf(self, y):
        return self.components.cdf(y).mean(0)

    def probabilities(self):
        return self.components.probabilities().mean(0)

    def log_prob(self, y):
        return torch.logsumexp(self.components.log_prob(y), dim=0) - math.log(len(self.params))

    icdf = Mixture.icdf


class ConcreteLayer(nn.Module):
    """Learned Concrete dropout; channel dropout for posterior prediction."""

    def __init__(self, layer, number):
        super().__init__()
        self.layer = layer
        self.number = number
        self.p_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.regularisation = torch.tensor(0.0)
        self._noise = None
        self._noise_key = None

    def forward(self, x, indices=None, mc_index=0, mc_samples=8, mc_seed=20261111):
        p = self.p_logit.sigmoid().clamp(0.001, 0.999)
        if self.training:
            uniform = torch.rand_like(x).clamp(1e-7, 1 - 1e-7)
            drop = torch.sigmoid((torch.logit(p) + torch.logit(uniform)) / 0.1)
        else:
            if indices is None:
                raise ValueError("MC evaluation requires forecast indices for exact replay.")
            count = int(indices.max().item()) + 1
            channels = x.shape[1]
            key = (mc_samples, channels, mc_seed, str(x.device))
            if self._noise_key != key or self._noise is None or len(self._noise) < count:
                gen = torch.Generator(device="cpu").manual_seed(mc_seed + 1009 * self.number)
                self._noise = torch.rand(count, mc_samples, channels, generator=gen).to(x.device)
                self._noise_key = key
            drop = (self._noise[indices, mc_index] < p).to(x.dtype)
            drop = drop.reshape(len(x), channels, *([1] * (x.ndim - 2)))
        weight = sum(v.square().sum() for v in self.layer.parameters())
        fan_in = self.layer.in_channels * math.prod(self.layer.kernel_size)
        entropy = p * p.log() + (1 - p) * torch.log1p(-p)
        self.regularisation = 1e-6 * weight / (1 - p) + 1e-3 * fan_in * entropy / len(x)
        return self.layer(x * (1 - drop) / (1 - p))


class VandalStation(nn.Module):
    def __init__(self, sample_grid, hidden=30, init_values=None, mc_forwards=8, mc_seed=20261111):
        super().__init__()
        self.mode = "vandal"
        self.own_history = True
        self.mc_forwards = mc_forwards
        self.mc_seed = mc_seed
        self.forecast_indices = None
        self.register_buffer("sample_grid", torch.tensor(sample_grid).reshape(1, -1, 1, 2))
        convs = [
            nn.Conv3d(2, hidden, 3, padding=(0, 1, 1)),
            nn.Conv3d(hidden, hidden, 3, padding=(0, 1, 1)),
            nn.Conv3d(hidden, hidden, 3, padding=(0, 1, 1)),
            nn.Conv3d(hidden, hidden, 1),
        ]
        heads = [
            nn.Conv2d(hidden + 14, hidden, 1),
            nn.Conv2d(hidden, hidden, 1),
            nn.Conv2d(hidden, 6, 1),
        ]
        self.encoder = nn.ModuleList(ConcreteLayer(c, i) for i, c in enumerate(convs))
        self.head = nn.ModuleList(ConcreteLayer(c, i + 4) for i, c in enumerate(heads))
        nn.init.normal_(self.head[-1].layer.weight, std=0.005)
        if init_values is not None:
            with torch.no_grad():
                self.head[-1].layer.bias.copy_(torch.tensor(init_values, dtype=torch.float32))

    def set_forecast_indices(self, indices):
        self.forecast_indices = indices

    def _pass(self, x, local, k):
        z = x
        for layer in self.encoder:
            z = F.relu(layer(z, self.forecast_indices, k, self.mc_forwards, self.mc_seed))
        z = F.grid_sample(
            z.squeeze(2), self.sample_grid.expand(len(x), -1, -1, -1), align_corners=True
        )
        z = torch.cat((z, local.permute(0, 2, 1).unsqueeze(-1)), dim=1)
        for i, layer in enumerate(self.head):
            z = layer(z, self.forecast_indices, k, self.mc_forwards, self.mc_seed)
            if i < len(self.head) - 1:
                z = F.relu(z)
        return constrain(z.squeeze(-1).permute(0, 2, 1), ymax=10000.0)

    def forward(self, x, u, local_history=None):
        if local_history is None:
            raise ValueError("Every gauge needs its own history.")
        return torch.stack(
            [
                self._pass(x, local_history, k)
                for k in range(1 if self.training else self.mc_forwards)
            ]
        )

    def distribution(self, p, u):
        return MCHurdle(p, u[:, None])

    def regularisation(self):
        return sum(layer.regularisation for layer in [*self.encoder, *self.head])
