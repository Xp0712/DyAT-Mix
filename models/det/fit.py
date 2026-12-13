import copy

import numpy as np
import torch
from scipy.stats import poisson

from models.det.model import LearnedDET


def learned_det(x, y, splits, cut, seed, folder, epochs=40):
    tr, val, ev = (splits[k] for k in ("train", "val", "test"))
    X = torch.as_tensor(x, device="cuda")
    Y = torch.as_tensor(y / cut, dtype=torch.float32, device="cuda")
    yt = y[tr]
    model = LearnedDET(np.mean(yt == 0), 0.1 * yt[yt > 0].min() / cut).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    rng = np.random.default_rng(seed)
    batch = min(4096, max(256, len(tr) // 32))
    best = np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / batch))):
            loss = model.loss(X[ids], Y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            value = sum(
                float(model.loss(X[v], Y[v])) * len(v)
                for v in np.array_split(val, int(np.ceil(len(val) / 4096)))
            ) / len(val)
        if not np.isfinite(value):
            raise FloatingPointError("DET validation loss")
        if value < best - 1e-7:
            best, chosen, weights = value, epoch, copy.deepcopy(model.state_dict())
        if epoch - chosen >= 6:
            break
    model.load_state_dict(weights)
    torch.save(weights, folder / "best.pt")
    points, scores, dispersions = [], [], []
    with torch.no_grad():
        for ids in np.array_split(ev, int(np.ceil(len(ev) / 512))):
            mu, phi, rho = (p.cpu().numpy().astype("d") for p in model.params(X[ids]))
            lam = mu ** (2 - rho) / ((2 - rho) * phi)
            jump = phi * (rho - 1) * mu ** (rho - 1)
            k = np.arange(1, int(poisson.ppf(1 - 1e-12, lam.max())) + 1)
            from scipy.special import gammaincc

            exceed = (
                poisson.pmf(k, lam[:, None])
                * gammaincc(k * (2 - rho) / (rho - 1), 1 / jump[:, None])
            ).sum(1)
            points.append(mu * cut)
            scores.append(exceed)
            dispersions.append(phi)
    return dict(
        point=np.concatenate(points),
        event=np.concatenate(scores),
        phi=np.concatenate(dispersions),
        rho=float(rho),
    ), dict(epoch=chosen, epochs_run=epoch)
