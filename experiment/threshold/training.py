import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from experiment.config import CFG

from .data import Panel
from .model import Forecast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / CFG["data_root"]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def objective(law, y, panel, tau, native):
    valid = y.isfinite()
    truth = y[valid].double()
    nll = -law.log_prob(y)[valid].mean()
    squared = (law.mean()[valid] - truth).square()
    rmse = (squared.mean() + 1e-10).sqrt()
    if native:
        return 0.1 * nll + 0.9 * rmse
    event = (truth > panel.cut).double()
    extreme = ((squared * event).mean() / panel.rate + 1e-10).sqrt()
    bce = torch.nn.functional.binary_cross_entropy(
        law.exceedance(panel.cut)[valid].clamp(1e-10, 1 - 1e-10), event
    )
    residual = (truth - law.u[valid]) / panel.cut
    level = tau[:, None].expand_as(y)[valid]
    quantile = torch.maximum(level * residual, (level - 1) * residual)
    pinball = (quantile * (truth > 0)).sum() / (truth > 0).sum().clamp_min(1)
    return 0.1 * nll + 0.45 * (rmse + extreme) / panel.cut + bce + 0.1 * pinball


@torch.no_grad()
def predict(panel, model, split, force_fixed=False):
    model.eval()
    blocks = []
    for ids, x, local, y in panel.batches(split):
        u = torch.full((len(x),), panel.cut, device="cuda")
        law = model(x, local, u, torch.full_like(u, 0.9), force_fixed)
        keep = y.isfinite()
        keys = ids[:, None] * y.shape[1] + torch.arange(y.shape[1], device="cuda")
        blocks.append(
            [
                a[keep].cpu().numpy()
                for a in (keys, y, law.mean(), law.exceedance(panel.cut), law.log_prob(y), law.u)
            ]
        )
    result = dict(zip(("id", "y", "mean", "prob", "ll", "u"), map(np.concatenate, zip(*blocks))))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("Nonfinite forecast")
    return result


def score(pred, cut, decision=None):
    label = pred["y"] > cut
    if not label.any() or label.all():
        raise ValueError("Event scoring requires both classes")
    if decision is None:
        precision, recall, levels = precision_recall_curve(label, pred["prob"])
        rates = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
        decision = float(levels[np.argmax(rates)])
    positive = pred["prob"] >= decision
    tp = int((positive & label).sum())
    npos, events = int(positive.sum()), int(label.sum())
    sq = (pred["mean"] - pred["y"]) ** 2
    return dict(
        extreme_rmse=float(np.sqrt(sq[label].mean())),
        f1=2 * tp / (npos + events),
        rmse=float(np.sqrt(sq.mean())),
        precision=tp / max(npos, 1),
        recall=tp / events,
        ap=float(average_precision_score(label, pred["prob"])),
        nll=float(-pred["ll"].mean()),
        decision=decision,
        n=len(label),
        events=events,
        tp=tp,
        fp=npos - tp,
        fn=events - tp,
        u_ratio_sd=float(np.std(pred["u"] / cut)),
    )


def fit(panel, arm, seed, folder, *, model_factory=Forecast):
    path = folder / "fit.json"
    ck = folder / "best.pt"
    if path.exists():
        rec = json.loads(path.read_text(encoding="utf8"))
        if sha(ck) != rec["sha256"]:
            raise ValueError(f"Changed checkpoint {ck}")
        return rec
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_factory(panel, arm, CFG).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    best, chosen = float("inf"), 0
    history = []
    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        for ids, x, local, y in panel.batches("train", True):
            z = torch.rand(len(x), device="cuda") * 1000
            i = z.long()
            anchor = torch.lerp(panel.quantiles[i], panel.quantiles[(i + 1).clamp_max(1000)], z - i)
            tau = 0.5 + 0.45 * z / 1000
            law = model(x, local, anchor, tau)
            loss = objective(law, y, panel, tau, arm == "DEMM")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), CFG["gradient_clip"], error_if_nonfinite=True
            )
            opt.step()
        val = score(predict(panel, model, "val"), panel.cut)
        criterion = val["extreme_rmse"] / panel.cut + 1 - val["f1"]
        history.append(dict(epoch=epoch, criterion=criterion, **val))
        if criterion < best - 1e-8:
            best, chosen = criterion, epoch
            torch.save(
                dict(weights=model.state_dict(), decision=val["decision"], epoch=epoch),
                ck.with_suffix(".tmp"),
            )
            ck.with_suffix(".tmp").replace(ck)
        if epoch - chosen >= CFG["patience"]:
            break
    rec = dict(
        dataset=panel.dataset,
        arm=arm,
        seed=seed,
        cut=panel.cut,
        epoch=chosen,
        epochs_run=epoch,
        parameters=sum(p.numel() for p in model.parameters()),
        sha256=sha(ck),
        validation=history[chosen - 1],
    )
    save(folder / "history.json", history)
    save(path, rec)
    print(f"{panel.dataset} {arm} {seed} fit complete", flush=True)
    return rec


def stage(arms, datasets, seeds, out):
    records = []
    for ds in datasets:
        panel = Panel(DATA, ds, CFG)
        for s in seeds:
            for arm in arms:
                records.append(fit(panel, arm, s, out / ds / arm / str(s)))
        del panel
    scored = []
    for ds in datasets:
        panel = Panel(DATA, ds, CFG)
        for rec in (r for r in records if r["dataset"] == ds):
            arm = rec["arm"]
            folder = out / ds / arm / str(rec["seed"])
            assert sha(folder / "best.pt") == rec["sha256"]
            state = torch.load(folder / "best.pt", weights_only=True)
            model = Forecast(panel, arm, CFG).cuda()
            model.load_state_dict(state["weights"])
            val = score(predict(panel, model, "val"), panel.cut)
            np.testing.assert_allclose(val["decision"], state["decision"], rtol=1e-10)
            pred = predict(panel, model, "test")
            metrics = score(pred, panel.cut, state["decision"])
            np.savez_compressed(folder / "test.npz", **pred)
            row = {**rec, **metrics}
            if arm == "P":
                fixed = predict(panel, model, "test", True)
                np.testing.assert_allclose(fixed["u"], panel.cut)
                row["fixed_intervention"] = score(fixed, panel.cut, state["decision"])
                row["transition_radius"] = float(
                    torch.linalg.eigvals(model.observer.matrix().detach()).abs().max().cpu()
                )
            scored.append(row)
        del panel
    return scored
