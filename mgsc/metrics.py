"""Calculate native-grid errors, pooling days, nodes and categories before averaging."""

import numpy as np


def errors(y, p):
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    if y.shape != p.shape or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Invalid predictions or targets")
    pos = y > 0
    if not pos.any():
        raise ValueError("No positive observations in evaluation split")
    # F1 uses the predicted mean count on all cells, including zero-count cells.
    alarm = p >= 0.5
    e = p - y
    return {
        "f1": float(2 * (pos & alarm).sum() / (pos.sum() + alarm.sum())),
        "mae_pos": float(np.abs(e[pos]).mean()),
        "mape_pos_pct": float(np.abs(e[pos] / y[pos]).mean() * 100),
        "mse_pos": float(np.square(e[pos]).mean()),
        "mae_all": float(np.abs(e).mean()),
        "mse_all": float(np.square(e).mean()),
    }


def by_category(y, p, names):
    return {str(k): errors(y[..., i], p[..., i]) for i, k in enumerate(names)}


def score(m):
    return m["mae_pos"] + m["mse_pos"] ** 0.5
