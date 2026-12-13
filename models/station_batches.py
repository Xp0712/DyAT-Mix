import numpy as np
import torch

from models.ding.model import ding_probabilities


def station_tensors(arrays, metadata, device):
    """Retain every gauge's own past values in addition to the spatial raster."""
    import torch

    panel = arrays["y"]
    mask = np.isfinite(panel)
    norm = metadata["normalization"]
    values = np.where(
        mask, (np.log1p(np.nan_to_num(panel)) - norm["log1p_mean"]) / norm["log1p_std"], 0
    )
    local = np.stack((values, mask.astype("float32")), axis=-1).astype("float32")
    return {
        **{k: torch.tensor(arrays[k], device=device) for k in ("inputs", "y")},
        "local_inputs": torch.tensor(local, device=device),
    }


def station_history(data, target):
    """B x station x (7 rainfall values and 7 corresponding masks)."""
    import torch

    history = target[:, None] + torch.arange(-7, 0, device=target.device)[None, :]
    return data["local_inputs"][history].permute(0, 2, 1, 3).flatten(2)


def batches(data, indices, batch_size, device, shuffle=False):
    import torch

    idx = np.array(indices, copy=True)
    if shuffle:
        np.random.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        target = torch.as_tensor(idx[start : start + batch_size], device=device)
        history = target[:, None] + torch.arange(-7, 0, device=device)[None, :]
        x = data["inputs"][history].permute(0, 2, 1, 3, 4).contiguous()
        yield x, data["y"][target], target


@torch.no_grad()
def prediction(model, data, indices, batch, threshold, device, return_aux=False):
    model.eval()
    points = []
    probs = []
    logs = []
    auxiliary = []
    for x, y, t in batches(data, indices, batch, device):
        u = torch.full((len(x),), threshold, device=device)
        if hasattr(model, "set_forecast_indices"):
            model.set_forecast_indices(t)
        p = model(x, u, station_history(data, t) if model.own_history else None)
        if model.mode == "dcnn":
            point = p
            labels = torch.where(point == 0, 0, torch.where(point > threshold, 2, 1))
            prob = torch.nn.functional.one_hot(labels, 3)
        elif model.mode == "ding":
            point = p[..., 0]
            prob = ding_probabilities(p)
            auxiliary.append(p[..., 1].cpu().numpy())
        else:
            d = model.distribution(p, u)
            point = d.mean()
            prob = d.probabilities()
            logs.append(d.log_prob(y).cpu().numpy())
        points.append(point.cpu().numpy())
        probs.append(prob.cpu().numpy())
    result = (np.concatenate(points), np.concatenate(probs), np.concatenate(logs) if logs else None)
    return result + (np.concatenate(auxiliary) if auxiliary else None,) if return_aux else result
