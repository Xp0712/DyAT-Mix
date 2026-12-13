import numpy as np
import torch

from experiment.inputs import load_panel


class Panel:
    def __init__(self, root, dataset, cfg):
        self.data_root, self.dataset, self.cfg = root, dataset, cfg
        self.station = dataset == "stations_local"
        self.arr, self.meta = load_panel(dataset, root)
        ar = self.arr
        clock = ar["times"].astype("datetime64[m]")
        for left, right in [("train", "val"), ("val", "test")]:
            assert clock[ar[left]].max() < clock[ar[right]].min()
        assert (
            np.datetime64(self.meta["normalization"]["last_fit_time"]) <= clock[ar["train"]].max()
        )
        positive = ar["y"][ar["train"]]
        self.cut = float(np.quantile(positive[positive > 0], 0.9))
        np.testing.assert_allclose(self.cut, self.meta["target_threshold"])
        np.testing.assert_allclose(
            ar["quantiles"],
            np.quantile(positive[positive > 0], np.linspace(0.5, 0.95, 1001)),
            rtol=1e-5,
        )
        self.rate = float((positive[np.isfinite(positive)] > self.cut).mean())
        self.grid = ar.get("sample_grid", np.zeros((1, 2), np.float32))
        self.quantiles = torch.as_tensor(ar["quantiles"], device="cuda")
        self.y = torch.as_tensor(ar["y"].reshape(len(clock), -1), device="cuda")
        if self.station:
            self.raster = torch.as_tensor(ar["inputs"], device="cuda")
            norm = self.meta["normalization"]
            z = (torch.log1p(self.y) - norm["log1p_mean"]) / norm["log1p_std"]
            self.local = torch.stack((z.nan_to_num(), self.y.isfinite().float()), -1)
        else:
            self.local = torch.as_tensor(ar["features"], device="cuda")

    def batches(self, split, shuffle=False):
        ids = self.arr[split]
        if shuffle:
            ids = np.random.permutation(ids)
        size = self.cfg["batch_size"][self.dataset]
        for offset in range(0, len(ids), size):
            idx = torch.as_tensor(ids[offset : offset + size], device="cuda")
            if self.station:
                lag = idx[:, None] + torch.arange(-7, 0, device="cuda")
                x = self.raster[lag].transpose(1, 2).contiguous()
                local = self.local[lag].transpose(1, 2)
            else:
                local = self.local[idx, None]
                x = local[:, 0].transpose(1, 2)[:, :, :, None, None]
            yield idx, x, local, self.y[idx]
