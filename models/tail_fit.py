import joblib
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from models.eqrn.model import fit_network
from models.gbex.model import fit_boost


def partition(x, y, ids, seed):
    tree = DecisionTreeRegressor(
        max_depth=6, min_samples_leaf=max(48, len(ids) // 256), max_features=0.9, random_state=seed
    )
    tree.fit(x[ids], np.log1p(y[ids]))
    leaves = tree.apply(x[ids])
    body = {leaf: np.sort(y[ids[leaves == leaf]]) for leaf in np.unique(leaves)}
    return tree, body


def thresholds(tree, body, x):
    leaves = tree.apply(x)
    lookup = np.zeros(tree.tree_.node_count)
    for leaf, values in body.items():
        lookup[leaf] = np.quantile(values, 0.9, method="inverted_cdf")
    return lookup[leaves]


def fit_tail(name, x, y, splits, scale, seed, out, levels):
    obs = y.astype("d") / scale
    tr, val, te = [splits[k] for k in ("train", "val", "test")]
    t = splits["times"][tr]
    training_u = np.empty(len(tr))
    for i, dates in enumerate(np.array_split(np.unique(t), 3)):
        held = (t >= dates[0]) & (t <= dates[-1])
        tree, body = partition(x, obs, tr[~held], seed + i)
        training_u[held] = thresholds(tree, body, x[tr[held]])
    tree, body = partition(x, obs, tr, seed)
    joblib.dump((tree, body), out / "bulk.joblib", compress=3)
    vus, tus = thresholds(tree, body, x[val]), thresholds(tree, body, x[te])

    def exceed(ids, u):
        delta = obs[ids] - u
        mask = delta > 0
        return np.column_stack((x[ids[mask]], u[mask])), delta[mask]

    xt, z = exceed(tr, training_u)
    xv, w = exceed(val, vus)
    if min(len(z), len(w)) == 0:
        raise ValueError("No conditional exceedances")
    fn = fit_network if name == "eqrn" else fit_boost
    sigma, xi, best, scores = fn(xt, z, xv, w, np.column_stack((x[te], tus)), seed, out)
    p = {
        "point": np.empty(len(te)),
        "probs": np.empty((len(te), 3)),
        "quantiles": np.empty((len(te), len(levels))),
        "u": tus * scale,
        "sigma": sigma * scale,
        "xi": xi,
    }
    leaves = tree.apply(x[te])
    for leaf in np.unique(leaves):
        ids = np.flatnonzero(leaves == leaf)
        values = body[leaf]
        u = tus[ids[0]]
        count = np.searchsorted(values, u, "right")
        mass = 1 - count / len(values)
        s, g = sigma[ids], xi[ids]
        p["point"][ids] = scale * (values[:count].sum() / len(values) + mass * (u + s / (1 - g)))

        def cdf(target):
            if target <= u:
                return np.searchsorted(values, target, "right") / len(values)
            return 1 - mass * np.exp(-np.log1p(g * (target - u) / s) / g)

        c0, c1 = cdf(0.0), cdf(1.0)
        p["probs"][ids, 0], p["probs"][ids, 1], p["probs"][ids, 2] = c0, c1 - c0, 1 - c1
        for j, level in enumerate(levels):
            if level <= count / len(values):
                q = values[int(np.ceil(len(values) * level)) - 1]
            else:
                q = u + s * np.expm1(g * np.log(mass / (1 - level))) / g
            p["quantiles"][ids, j] = scale * q
    return p, {
        "best_epoch": best,
        "epochs_run": len(scores),
        "training_exceedances": len(z),
        "validation_exceedances": len(w),
    }
