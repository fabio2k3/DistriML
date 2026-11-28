"""Utilidades comunes de las pruebas de estrés: datasets sintéticos, tamaño en disco y entrenamiento en proceso."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from distriml.common import catalog

ALL_ALGORITHMS = [d.algorithm for d in catalog.CATALOG.values()]
NEW_ALGORITHMS = ["knn_classifier", "knn_regressor", "nearest_centroid", "least_squares",
                  "softmax_regression", "linear_regression_gd"]
CLASSIFIERS = [d.algorithm for d in catalog.CATALOG.values() if d.task == "classification"]
REGRESSORS = [d.algorithm for d in catalog.CATALOG.values() if d.task == "regression"]


def task_of(algorithm: str) -> str:
    return catalog.BY_ALGORITHM[algorithm].task


def make_csv(n: int, d: int = 10, classes: int = 3, regression: bool = False, seed: int = 0) -> bytes:
    """CSV con `d` características gaussianas y la etiqueta en la última columna (entera o continua)."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    y = rng.randn(n) if regression else rng.randint(0, classes, n)
    out = io.StringIO()
    out.write(",".join(f"f{i}" for i in range(d)) + ",label\n")
    for row, label in zip(X, y):
        out.write(",".join(f"{v:.5f}" for v in row) + f",{label}\n")
    return out.getvalue().encode()


def make_csv_for(algorithm: str, n: int, d: int = 10, classes: int = 3, seed: int = 0) -> bytes:
    return make_csv(n, d, classes, regression=task_of(algorithm) == "regression", seed=seed)


def rows_csv(rows: list[str], header: str = "a,b,label") -> bytes:
    return (header + "\n" + "\n".join(rows) + "\n").encode()


def dir_bytes(path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
