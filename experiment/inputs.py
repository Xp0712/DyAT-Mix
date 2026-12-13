"""Read the four fixed chronological panels from the packaged CSV files."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_panel(dataset, root=DATA):
    directory = root / dataset

    def read(name, **options):
        return pd.read_csv(directory / f"{name}.csv", float_precision="round_trip", **options)

    metadata = read("metadata").iloc[0]
    norm = {k: metadata["normalization." + k] for k in ("last_fit_time", "log1p_mean", "log1p_std")}
    meta = {"normalization": norm, "target_threshold": float(metadata["target_threshold"])}
    if dataset == "stations_local":
        clock = read("clock")
        sites = read("stations", dtype={"station": str})
        targets = read("targets", dtype="float32")
        np.testing.assert_array_equal(targets.columns, sites.station)
        nx, ny = len(read("grid_lon")), len(read("grid_lat"))
        raster = read("raster", dtype="float32").to_numpy().reshape(len(clock), 2, ny, nx)
        arrays = dict(
            y=targets.to_numpy(),
            inputs=raster,
            stations=sites.station.to_numpy(str),
            sample_grid=sites[["sample_x", "sample_y"]].to_numpy("float32"),
        )
    else:
        clock = read("cases", dtype={"series": str})

        def lags(prefix):
            return clock[[f"{prefix}_{i}" for i in range(7, 0, -1)]].to_numpy("float32")

        arrays = dict(
            y=clock.target.to_numpy("float32"),
            series=clock.series.to_numpy(str),
            history=lags("lag"),
            features=np.stack([lags("z"), lags("observed")], axis=-1),
        )
    arrays.update(
        {split: np.flatnonzero(clock.split == split) for split in ("train", "val", "test")}
    )
    arrays["times"] = clock.time.to_numpy(str)
    arrays["quantiles"] = read("quantiles").positive_quantile.to_numpy("float32")
    return arrays, meta


def baseline_inputs(arrays, dataset, cut):
    """Recover the seven lags, observation mask and six calendar terms used by the baselines."""
    if dataset == "stations_local":
        sites = arrays["stations"]
        eligible = np.concatenate([arrays[key] for key in ("train", "val", "test")])
        time, site = np.where(
            np.isfinite(arrays["y"]) & np.isin(np.arange(len(arrays["y"])), eligible)[:, None]
        )
        source = time * len(sites) + site
        raw = arrays["y"][time[:, None] - np.arange(7, 0, -1), site[:, None]]
        series = sites[site]
    else:
        source = time = np.arange(len(arrays["y"]))
        raw = arrays["history"]
        series = arrays["series"]
    times = arrays["times"][time]
    date = pd.DatetimeIndex(times)
    calendar = np.column_stack(
        [
            fn(2 * np.pi * values / period)
            for values, period in (
                (date.hour.to_numpy() + date.minute.to_numpy() / 60, 24),
                (date.dayofweek.to_numpy(), 7),
                (date.dayofyear.to_numpy(), 365.25),
            )
            for fn in (np.sin, np.cos)
        ]
    ).astype("float32")
    splits = {key: np.flatnonzero(np.isin(time, arrays[key])) for key in ("train", "val", "test")}
    return dict(
        source_indices=source,
        raw_history=raw,
        history=np.log1p(np.nan_to_num(raw) / cut),
        mask=np.isfinite(raw),
        features=calendar,
        times=times,
        series=series,
        **splits,
    )
