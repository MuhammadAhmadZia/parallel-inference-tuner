"""Small deterministic models for tests and demos (importable by worker processes)."""

from __future__ import annotations

import time

import numpy as np


class FixedCostModel:
    """predict(X) costs `base_s + per_row_s * len(X)` seconds of CPU work (busy loop), single-threaded."""

    def __init__(self, base_s: float = 0.0005, per_row_s: float = 0.00002):
        self.base_s = base_s
        self.per_row_s = per_row_s

    def predict(self, X):
        end = time.perf_counter() + self.base_s + self.per_row_s * len(X)
        x = 0.0
        while time.perf_counter() < end:
            x += 1.0
        return np.zeros(len(X))


def make_model():
    return FixedCostModel()


def make_sklearn_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 20))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int)
    return HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(X, y)
