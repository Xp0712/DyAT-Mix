import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TailNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 2)
        )

    def forward(self, x):
        a, b = self.net(x).unbind(1)
        xi = 0.001 + 0.698 * b.sigmoid()
        return (F.softplus(a) + 1e-4) / (1 + xi), xi


def fit_network(x, z, v, w, test, seed, out):
    tensors = [torch.tensor(a, dtype=torch.float32) for a in (x, z, v, w, test)]
    x, z, v, w, test = tensors
    model = TailNet(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.003)

    def loss(x, z):
        sigma, xi = model(x)
        return (sigma.log() + (1 + 1 / xi) * torch.log1p(xi * z / sigma)).mean()

    best = np.inf
    history = []
    for epoch in range(1, 81):
        for ids in torch.randperm(len(z)).split(min(1024, max(64, len(z) // 20))):
            obj = loss(x[ids], z[ids])
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        with torch.no_grad():
            score = float(loss(v, w))
        if not np.isfinite(score):
            raise ValueError("Invalid EQRN validation score")
        history.append(score)
        if score < best - 1e-7:
            best, epoch_best = score, epoch
            weights = {k: t.clone() for k, t in model.state_dict().items()}
        if epoch - epoch_best >= 8:
            break
    model.load_state_dict(weights)
    torch.save(weights, out / "best.pt")
    with torch.no_grad():
        sigma, xi = model(test)
    return sigma.numpy(), xi.numpy(), epoch_best, history
