import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def select_threshold(y, value, cut):
    precision, recall, thresholds = precision_recall_curve(y > cut, value)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def evaluate(y, point, value, cut, decision, curve=None):
    y, point, value = (np.asarray(a).reshape(-1) for a in (y, point, value))
    if not (len(y) == len(point) == len(value)) or not all(
        np.isfinite(a).all() for a in (y, point, value)
    ):
        raise ValueError("Invalid scoring population or nonfinite prediction")
    event = y > cut
    if not (event.any() and (~event).any()):
        raise ValueError("Both event classes required")
    hit = value >= decision
    tp = int((event & hit).sum())
    fp = int((~event & hit).sum())
    fn = int((event & ~hit).sum())
    err = (point.astype("d") - y) ** 2
    if curve is not None:
        fpr, tpr, level = roc_curve(event, value, drop_intermediate=False)
        np.savez_compressed(curve, fpr=fpr, tpr=tpr, thresholds=level)
    return dict(
        n=len(y),
        events=int(event.sum()),
        decision=float(decision),
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / (2 * tp + fp + fn),
        precision=tp / max(1, tp + fp),
        recall=tp / (tp + fn),
        roc_auc=float(roc_auc_score(event, value)),
        ap=float(average_precision_score(event, value)),
        extreme_rmse=float(np.sqrt(err[event].mean())),
        rmse=float(np.sqrt(err.mean())),
    )
