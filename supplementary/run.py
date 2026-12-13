"""Run from the repository root with python -B -m supplementary.run."""

import argparse
import json
import msvcrt
import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch

from experiment.config import CFG
from experiment.threshold.data import Panel
from experiment.threshold.training import DATA, fit, save

from .evaluate import evaluate_real, forecast, simulation
from .observers import REAL_ARMS, SIM_ARMS, build
from .panels import DOSES, SimPanel, corrupt, raster_from, station_projection
from .report import summarize

HERE = Path(__file__).resolve().parent
SIM = ("fixed", "slow", "step")


def run_arm(panel, arm, seed, root, mapping, reps, angles):
    folder = root/panel.dataset/arm/str(seed)
    if (folder/"done.json").is_file():
        return
    print(f"{datetime.now().isoformat(timespec='seconds')} {panel.dataset} {arm} seed {seed}", flush=True)
    rec = fit(panel, arm, seed, folder, model_factory=build)
    ck = torch.load(folder/"best.pt", weights_only=True)
    model = build(panel, arm, CFG).cuda().eval()
    model.load_state_dict(ck["weights"], strict=True)
    model.requires_grad_(False)
    if panel.dataset.startswith("sim_"):
        simulation(panel, model, ck["decision"], folder, reps)
    else:
        evaluate_real(panel, model, ck["decision"], mapping, folder, reps, angles)
    save(folder/"done.json", dict(checkpoint=rec["sha256"], best_epoch=ck["epoch"],
                                 decision=ck["decision"]))


def smoke():
    # Exercise real preprocessing and clean reference on every packaged panel.
    with torch.no_grad():
        for ds in CFG["datasets"]:
            panel = Panel(DATA, ds, CFG)
            panel.arr["test"] = panel.arr["test"][:2]
            mapping = station_projection(panel) if panel.station else None
            model = build(panel, "P", CFG).cuda().eval()
            forecast(panel, model, mapping)
            idx,x,loc,_ = next(panel.batches("test"))
            for kind, doses in DOSES.items():
                pert = corrupt(loc, model.norm, kind, doses[-1], 2, int(idx[0]))
                torch.testing.assert_close(pert, corrupt(loc, model.norm, kind, doses[-1], 2, int(idx[0])))
                assert raster_from(pert, mapping).shape == x.shape
            print(f"preflight inputs {ds} OK", flush=True)
    # Use isolated weights, very short training, real test metrics and full report code.
    CFG["epochs"] = 1
    with tempfile.TemporaryDirectory(dir=HERE, prefix="preflight_") as scratch:
        root = Path(scratch)
        toy = SimPanel("step", CFG, small=True)
        toy.dataset = "mini"
        toy.cfg["batch_size"]["mini"] = 128
        toy.arr["train"] = toy.arr["train"][:256]
        # Both step regimes and representative extremes must reach the bootstrap.
        assert (toy.arr["y"][toy.arr["test"]] > toy.cut).any()
        for arm in REAL_ARMS:
            run_arm(toy, arm, 1, root, None, 1, 2)
        for kind in SIM:
            panel = SimPanel(kind, CFG, small=True)
            run_arm(panel, "P", 1, root, None, 1, 2)
        summarize(root, ["mini"], [1], 1, 32)
        table = pd.read_csv(root/"summary"/"paired_gain_intervals.csv")
        assert len(table) == 2*(sum(map(len,DOSES.values()))+len(DOSES))
        assert table.gain.notna().all()
        assert table.time_low.notna().all()
    print("preflight passed", flush=True)


def formal():
    root = HERE/"results"
    root.mkdir(exist_ok=True)
    with (root/"run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        settings = dict(datasets=CFG["datasets"], seeds=CFG["seeds"], arms=REAL_ARMS,
                        synthetic=SIM, simulation_arms=SIM_ARMS, replicates=3,
                        drive_directions=8, time_resamples=2000, config=CFG,
                        python=sys.executable, torch=torch.__version__, device=torch.cuda.get_device_name())
        save(root/"protocol.json", settings)
        failures = []
        try:
            save(root/"status.json", dict(status="running", pid=os.getpid()))
            for ds in [*CFG["datasets"], *("sim_"+k for k in SIM)]:
                sim = ds.startswith("sim_")
                panel = SimPanel(ds[4:], CFG) if sim else Panel(DATA, ds, CFG)
                mapping = station_projection(panel) if panel.station else None
                for seed in CFG["seeds"]:
                    for arm in SIM_ARMS if sim else REAL_ARMS:
                        try:
                            run_arm(panel, arm, seed, root, mapping, 3, 8)
                        except Exception:
                            failures.append(dict(dataset=ds, arm=arm, seed=seed, error=traceback.format_exc()))
                            print(failures[-1]["error"], file=sys.stderr, flush=True)
                            save(root/"status.json", dict(status="running_with_errors", failures=failures))
                            torch.cuda.empty_cache()
                del panel
            if failures:
                raise RuntimeError(f"{len(failures)} run(s) failed. See status.json and stderr.log.")
            summarize(root, CFG["datasets"], CFG["seeds"], 3, 2000)
            save(root/"status.json", dict(status="complete", completed=datetime.now().isoformat()))
        except BaseException:
            save(root/"status.json", dict(status="incomplete", failures=failures, last_error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.preflight:
        smoke()
    else:
        formal()
