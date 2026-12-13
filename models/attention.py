import torch
from torch import nn
from torch.nn import functional as F


class AttentionForecast(nn.Module):
    """Single forecast query attending to the ordered, masked historical tokens."""

    def __init__(self, shared, zero_rate, noise_sd):
        super().__init__()
        self.shared = shared
        self.alpha = (1 - zero_rate) / max(zero_rate, 0.001)
        self.noise_sd = noise_sd
        self.emb = nn.Linear(2, 16)
        self.pos = nn.Parameter(torch.randn(7, 16) * 0.02)
        self.kv = nn.Linear(16, 32)
        self.query = nn.Linear(20, 16)
        self.project = nn.Linear(20, 8)
        self.norm = nn.LayerNorm(16)
        self.ff = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
        self.head = nn.Linear(16, 1)

    def forward(self, x, perturb):
        logged, mask = x[:, :7], x[:, 7:14]
        h = logged.expm1()
        if perturb:
            noise = torch.randn_like(h) * self.noise_sd
            if self.shared:
                h = torch.where(h == 0, noise.clamp_min(0), h)
            else:
                h = h + noise
        h = h * mask
        mean = h.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        sd = (
            ((h - mean).square() * mask).sum(1, keepdim=True)
            / mask.sum(1, keepdim=True).clamp_min(1)
            + 1e-4
        ).sqrt()
        emb = self.emb(torch.stack(((h - mean) / sd, mask), dim=2)) + self.pos
        keys, values = self.kv(emb).chunk(2, dim=2)
        q = self.query(x)
        tau, delta = self.project(x).split([1, 7], dim=1)
        scores = (q[:, None] * keys).sum(2) * 0.25 * (F.softplus(tau) + 0.01) + delta
        if self.shared:
            scores = scores * torch.where(logged == 0, self.alpha, 1.0)
        scores = scores.masked_fill((mask == 0) & (mask.sum(1, keepdim=True) > 0), -1e4)
        state = self.norm(q + (scores.softmax(1)[:, :, None] * values).sum(1))
        return F.softplus(self.head(state + self.ff(state)).squeeze(1)) + 1e-6
