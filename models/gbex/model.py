import joblib
import numpy as np
from sklearn.tree import DecisionTreeRegressor


def derivatives(z, theta, j):
    scale, xi = np.exp(theta[:, 0]), theta[:, 1]
    r = z / scale
    v = 1 + xi * r
    if j == 0:
        return 1 - (1 + xi) * r / v
    return -np.log1p(xi * r) / xi**2 + (1 + 1 / xi) * r / v


def add(theta, tree, x, j, lr):
    theta[:, j] += lr * tree.predict(x)
    bounds = (-9, 7) if j == 0 else (0.001, 0.699)
    theta[:, j] = np.clip(theta[:, j], *bounds)


def fit_boost(x, z, v, w, test, seed, out):
    rng = np.random.default_rng(seed)
    initial = [np.log(max(z.mean() * 0.8, 1e-4)), 0.2]
    a, b = np.tile(initial, (len(x), 1)), np.tile(initial, (len(v), 1))
    trees, history = [], []
    best = np.inf
    for epoch in range(1, 151):
        ids = rng.choice(len(z), max(1, int(0.75 * len(z))), replace=False)
        pair = []
        for j, lr in enumerate((0.08, 0.025)):
            theta = a[ids].copy()
            grad = derivatives(z[ids], theta, j)
            theta[:, j] += 0.0001
            hess = (derivatives(z[ids], theta, j) - grad) / 0.0001
            tree = DecisionTreeRegressor(
                max_depth=2 if j == 0 else 1,
                min_samples_leaf=max(12, len(ids) // 200),
                random_state=seed,
            )
            tree.fit(x[ids], -grad)
            leaves = tree.apply(x[ids])
            for leaf in np.unique(leaves):
                mask = leaves == leaf
                step = -grad[mask].sum() / max(hess[mask].sum(), 1e-6)
                tree.tree_.value[leaf, 0, 0] = np.clip(step, -1, 1)
            add(a, tree, x, j, lr)
            add(b, tree, v, j, lr)
            pair.append(tree)
        trees.append(pair)
        score = np.mean(b[:, 0] + (1 + 1 / b[:, 1]) * np.log1p(b[:, 1] * w / np.exp(b[:, 0])))
        if not np.isfinite(score):
            raise ValueError("Invalid GBEX validation score")
        history.append(float(score))
        if score < best - 1e-7:
            best, epoch_best = score, epoch
        if epoch - epoch_best >= 15:
            break
    joblib.dump((initial, trees[:epoch_best]), out / "best.joblib")
    theta = np.tile(initial, (len(test), 1))
    for pair in trees[:epoch_best]:
        for j, lr in enumerate((0.08, 0.025)):
            add(theta, pair[j], test, j, lr)
    return np.exp(theta[:, 0]), theta[:, 1], epoch_best, history
