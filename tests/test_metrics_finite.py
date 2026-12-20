"""Un modelo con métricas no finitas no se guarda: el worker lo reporta como fallo de entrenamiento."""
import numpy as np
import pytest

from distriml.common import algorithms


class Exploding:
    """Estimador cuyas predicciones desbordan."""

    def partial_fit(self, X, y, classes=None):
        return self

    def predict(self, X):
        return np.full(len(X), 1e200)


def state():
    return {"estimator": Exploding(), "feature_mean": [0.0], "feature_std": [1.0], "classes": None, "class_names": None}


def test_evaluate_full_raises_when_the_mse_overflows():
    with pytest.raises(ValueError, match="no finitas"):
        algorithms.evaluate_full(state(), "linear_regression_gd", np.zeros((3, 1)), np.zeros(3))


def test_train_batch_raises_when_the_score_is_not_finite(monkeypatch):
    monkeypatch.setattr(algorithms, "_score", lambda *a, **k: float("-inf"))
    with pytest.raises(ValueError, match="no finitas"):
        algorithms.train_batch(state(), "linear_regression_gd", np.zeros((3, 1)), np.zeros(3))


def test_finite_metrics_pass_untouched():
    algorithms._require_finite({"n": 3, "score": 0.5, "mse": 1e300})
