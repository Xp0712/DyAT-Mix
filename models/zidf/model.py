import torch
from torch import nn
from torch.nn import functional as F

from models.attention import AttentionForecast


class ZIDF(AttentionForecast):
    """Scalar DDPM replaces the author's multistep U-Net (three pooling layers)."""

    def __init__(self, shared, zero_rate, noise_sd):
        super().__init__(shared, zero_rate, noise_sd)
        self.time_emb = nn.Embedding(1000, 12)
        self.eps = nn.Sequential(
            nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        beta = torch.linspace(0.0001, 0.02, 1000)
        self.register_buffer("beta", beta)
        self.register_buffer("abar", (1 - beta).cumprod(0))

    def loss(self, x, y):
        pred = self.forward(x, self.training)
        noise = torch.randn_like(y)
        t = torch.randint(1000, (len(y),), device=y.device)
        a = self.abar[t]
        xt = a.sqrt() * y + (1 - a).sqrt() * noise
        eps = self.eps(torch.cat((xt[:, None], self.time_emb(t)), 1)).squeeze(1)
        noisy_target = y + self.noise_sd * torch.randn_like(y) if self.training else y
        return F.mse_loss(pred, noisy_target) + F.mse_loss(eps, noise)

    def predict(self, x):
        z = self.forward(x, True)
        for t in reversed(range(1000)):
            emb = self.time_emb.weight[t].expand(len(z), -1)
            eps = self.eps(torch.cat((z[:, None], emb), 1)).squeeze(1)
            beta = self.beta[t]
            z = (z - beta / (1 - self.abar[t]).sqrt() * eps) / (1 - beta).sqrt()
            if t:
                z = z + beta.sqrt() * torch.randn_like(z)
        return {"point": z.clamp_min(0)}
