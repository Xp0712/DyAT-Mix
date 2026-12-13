import copy

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from scipy.stats import nbinom

from models.bqn.model import BQN, bernstein
from models.deepar.model import DeepAR
from models.zidf.model import ZIDF

LEVELS = np.array([0.025, 0.05, 0.5, 0.9, 0.95, 0.975, 0.99])


def fit_neural(name, dataset, x, y, split, scale, seed, out):
    train = split["train"]
    Y = torch.tensor(y / scale, device="cuda", dtype=torch.float32)
    X = torch.tensor(x, device="cuda")
    zeros = np.mean(y[train] == 0)
    pos = y[train][y[train] > 0]
    noise = 0.1 * float(pos.mean() / scale)
    if name == "bqn":
        model = BQN()
    elif name == "deepar":
        model = DeepAR(dataset == "hourly_users", scale)
    else:
        model = ZIDF(False, zeros, noise)
    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    batch = min(4096, max(256, len(train) // 32))
    best, best_epoch = np.inf, 0
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, 41):
        model.train()
        tr_loss = torch.zeros((), device="cuda")
        for ids in np.array_split(rng.permutation(train), int(np.ceil(len(train) / batch))):
            idx = torch.as_tensor(ids, device="cuda")
            loss = model.loss(X[idx], Y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tr_loss += loss.detach() * len(ids)
        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(776)
            score = torch.zeros((), device="cuda")
            for ids in np.array_split(split["val"], max(1, int(np.ceil(len(split["val"]) / 8192)))):
                idx = torch.as_tensor(ids, device="cuda")
                score += model.loss(X[idx], Y[idx]) * len(ids)
        val = score.item() / len(split["val"])
        history.append([epoch, tr_loss.item() / len(train), val])
        if not np.isfinite(history[-1]).all():
            raise FloatingPointError((dataset, name, seed, epoch, history[-1]))
        if val < best - 1e-7:
            best, best_epoch = val, epoch
            weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= 6:
            break
    model.load_state_dict(weights)
    torch.save(weights, out / "best.pt")
    with torch.no_grad():
        torch.cuda.manual_seed(seed + 13579)
        predictions = [
            model.predict(X[ids])
            for ids in np.array_split(split["test"], int(np.ceil(len(split["test"]) / 8192)))
        ]
    pred = {
        k: torch.cat([p[k] for p in predictions]).cpu().numpy().astype("d") for k in predictions[0]
    }
    pred["point"] *= scale
    return pred, {"epochs_run": epoch, "best_epoch": best_epoch, "batch_size": batch}


def distribution(name, dataset, p, scale):
    if name == "zidf":
        return
    if name in ("eqrn", "gbex"):
        return
    if name == "bqn":
        coeff = p["coeff"] * scale
        basis = bernstein(torch.from_numpy(LEVELS)).numpy()
        p["quantiles"] = coeff @ basis
        from scipy.special import comb

        k = np.arange(coeff.shape[1])

        def cdf(target):
            lo, hi = np.zeros(len(coeff)), np.ones(len(coeff))
            for _ in range(22):
                m = ((lo + hi) * 0.5)[:, None]
                q = (coeff * comb(12, k) * m**k * (1 - m) ** (12 - k)).sum(1)
                below = q <= target
                lo, hi = np.where(below, m[:, 0], lo), np.where(below, hi, m[:, 0])
            return np.where(
                target < coeff[:, 0], 0, np.where(target >= coeff[:, -1], 1, 0.5 * (lo + hi))
            )

        mass, at_event = cdf(0), cdf(scale)
    else:
        a, b = p["param1"], p["param2"]
        if dataset == "hourly_users":
            prob = b / (a + b)
            p["quantiles"] = nbinom.ppf(LEVELS[None, :], b[:, None], prob[:, None])
            mass, at_event = nbinom.pmf(0, b, prob), nbinom.cdf(np.floor(scale), b, prob)
        else:
            p["quantiles"] = scale * np.maximum(0, a[:, None] + b[:, None] * ndtri(LEVELS))
            mass, at_event = ndtr(-a / b), ndtr((1 - a) / b)
    p["probs"] = np.column_stack((mass, at_event - mass, 1 - at_event))
