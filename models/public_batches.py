import numpy as np
import torch

from models.ding.model import ding_probabilities
from models.vandal.model import ConcreteLayer


def tensor_data(arr, device):
    return {
        "features": torch.as_tensor(arr["features"], device=device),
        "y": torch.as_tensor(arr["y"], device=device).unsqueeze(-1),
    }


def batches(data, indices, batch, device, shuffle=False):
    ids = np.random.permutation(indices) if shuffle else indices
    for start in range(0, len(ids), batch):
        t = torch.as_tensor(ids[start : start + batch], device=device)
        f = data["features"][t]
        yield (
            f.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1),
            data["y"][t],
            t,
            f.reshape(len(t), 1, 14),
        )


def reserve_mc_noise(model, n, device):
    if model.mode != "vandal":
        return
    for layer in model.modules():
        if isinstance(layer, ConcreteLayer):
            channels = layer.layer.in_channels
            gen = torch.Generator(device="cpu").manual_seed(model.mc_seed + 1009 * layer.number)
            layer._noise = torch.rand(n, model.mc_forwards, channels, generator=gen).to(device)
            layer._noise_key = (
                model.mc_forwards,
                channels,
                model.mc_seed,
                str(torch.device(device)),
            )


@torch.no_grad()
def prediction(model, data, indices, batch, threshold, device, intervals=False):
    model.eval()
    points = []
    probabilities = []
    logs = []
    events = []
    bounds = []
    for x, y, t, local in batches(data, indices, batch, device):
        u = torch.full((len(x),), threshold, device=device)
        if hasattr(model, "set_forecast_indices"):
            model.set_forecast_indices(t)
        p = model(x, u, local)
        if model.mode == "dcnn":
            point = p
            labels = torch.where(point == 0, 0, torch.where(point > threshold, 2, 1))
            prob = torch.nn.functional.one_hot(labels, 3)
        elif model.mode == "ding":
            point = p[..., 0]
            prob = ding_probabilities(p)
            events.append(p[..., 1].cpu().numpy())
        else:
            dist = model.distribution(p, u)
            point = dist.mean()
            prob = dist.probabilities()
            logs.append(dist.log_prob(y).cpu().numpy())
            if intervals:
                bounds.append(
                    torch.stack([dist.icdf(q) for q in (0.025, 0.975)], dim=-1).cpu().numpy()
                )
        points.append(point.cpu().numpy())
        probabilities.append(prob.cpu().numpy())
    return (
        np.concatenate(points),
        np.concatenate(probabilities),
        np.concatenate(logs) if logs else None,
        np.concatenate(events) if events else None,
        np.concatenate(bounds) if bounds else None,
    )
