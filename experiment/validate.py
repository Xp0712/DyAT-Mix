"""Validate input digests, split ordering, forecast gradients and fixed-threshold interventions."""

import numpy as np
import pandas as pd
import torch

from experiment.config import CFG
from experiment.threshold.data import Panel
from experiment.threshold.model import Forecast
from experiment.threshold.training import DATA, objective, sha


def validate(destination):
    for rel, expected in pd.read_csv(DATA / "checksums.csv").itertuples(index=False, name=None):
        assert sha(DATA / rel) == expected, rel
    rows = []
    for ds in CFG["datasets"]:
        p = Panel(DATA, ds, CFG)
        ids, x, local, y = next(p.batches("train"))
        ids, x, local, y = ids[:8], x[:8], local[:8], y[:8]
        tau = torch.full((len(ids),), 0.9, device="cuda")
        anchor = torch.full_like(tau, p.cut)
        counts = {}
        for arm in [*CFG["stage1"], *CFG["stage2"], *CFG["sensitivity"]]:
            torch.manual_seed(271828)
            model = Forecast(p, arm, CFG).cuda()
            law = model(x, local, anchor, tau)
            loss = objective(law, y, p, tau, arm == "DEMM")
            assert torch.isfinite(loss)
            loss.backward()
            assert all(
                v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()
            )
            with torch.no_grad():
                fixed = model(x, local, anchor, tau, True)
                base = model.core(x, local, anchor[:, None].expand_as(y))
                torch.testing.assert_close(fixed.mean(), base.mean(), rtol=0, atol=0)
                torch.testing.assert_close(
                    fixed.exceedance(p.cut), base.exceedance(p.cut), rtol=0, atol=0
                )
            counts[arm] = sum(v.numel() for v in model.parameters())
        assert counts["P"] == counts["P_static"] and counts["DEMM"] == counts["loss_only"]
        train = p.arr["y"][p.arr["train"]]
        train = train[np.isfinite(train)]
        rows.append(
            dict(
                dataset=ds,
                cut=p.cut,
                zero=float((train == 0).mean()),
                extreme_rate=p.rate,
                train_labels=len(train),
                parameters=counts,
            )
        )
    pd.json_normalize(rows).to_csv(destination / "preflight.csv", index=False)
