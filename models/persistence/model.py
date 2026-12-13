import numpy as np


def predict(data, ids, mean, rate):
    last = data.a["raw_history"][ids, -1]
    point = np.where(np.isfinite(last), last, mean)
    return point, point
