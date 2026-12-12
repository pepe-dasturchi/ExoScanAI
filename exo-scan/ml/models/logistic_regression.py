"""Baseline Logistic Regression classifier with balanced class weighting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


class LogisticRegressionModel:
    """L2-regularized Logistic Regression with inverse-frequency class balancing."""

    def __init__(
        self,
        *,
        c_reg: float = 1.0,
        max_iter: int = 600,
        lr: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.c_reg = c_reg
        self.max_iter = max_iter
        self.lr = lr
        self.seed = seed
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.backend: str = "python-gd"
        self._sk_model: Any = None

    def fit(self, x_train: list[list[float]], y_train: list[int]) -> LogisticRegressionModel:
        if not x_train:
            raise ValueError("Empty training set")
        try:
            import numpy as np
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(
                C=self.c_reg,
                class_weight="balanced",
                max_iter=max(1000, self.max_iter),
                random_state=self.seed,
            )
            clf.fit(np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=int))
            self._sk_model = clf
            self.weights = [float(w) for w in clf.coef_[0]]
            self.bias = float(clf.intercept_[0])
            self.backend = "scikit-learn"
            return self
        except ImportError:
            pass

        n = len(x_train)
        d = len(x_train[0])
        n_pos = max(1, sum(y_train))
        n_neg = max(1, n - n_pos)
        w_pos = n / (2.0 * n_pos)
        w_neg = n / (2.0 * n_neg)
        l2_lambda = 1.0 / (max(1e-4, self.c_reg) * n)

        w = [0.0] * d
        b = 0.0
        m_w = [0.0] * d
        v_w = [0.0] * d
        m_b = 0.0
        v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, self.max_iter + 1):
            grad_w = [0.0] * d
            grad_b = 0.0
            for xi, yi in zip(x_train, y_train, strict=True):
                z = sum(wj * xij for wj, xij in zip(w, xi, strict=True)) + b
                p = _sigmoid(z)
                sw = w_pos if yi == 1 else w_neg
                err = (p - yi) * sw
                grad_b += err
                for j in range(d):
                    grad_w[j] += err * xi[j]

            grad_b /= n
            for j in range(d):
                grad_w[j] = (grad_w[j] / n) + l2_lambda * w[j]

            for j in range(d):
                m_w[j] = beta1 * m_w[j] + (1 - beta1) * grad_w[j]
                v_w[j] = beta2 * v_w[j] + (1 - beta2) * (grad_w[j] ** 2)
                mh = m_w[j] / (1 - beta1**step)
                vh = v_w[j] / (1 - beta2**step)
                w[j] -= self.lr * mh / (math.sqrt(vh) + eps)

            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b**2)
            b -= self.lr * (m_b / (1 - beta1**step)) / (math.sqrt(v_b / (1 - beta2**step)) + eps)

        self.weights = w
        self.bias = b
        self.backend = "python-adam-l2"
        return self

    def predict_scores(self, x: list[list[float]]) -> list[float]:
        if not x:
            return []
        if self._sk_model is not None:
            import numpy as np

            probs = self._sk_model.predict_proba(np.asarray(x, dtype=float))[:, 1]
            return [float(p) for p in probs]
        weights = self.weights
        bias = self.bias
        return [
            _sigmoid(sum(wj * xij for wj, xij in zip(weights, xi, strict=True)) + bias)
            for xi in x
        ]

    def save(self, path: Path) -> None:
        native_artifact: str | None = None
        if self._sk_model is not None:
            try:
                import joblib

                native_path = path.with_suffix(".joblib")
                joblib.dump(self._sk_model, native_path)
                native_artifact = native_path.name
            except ImportError:
                native_artifact = None

        payload = {
            "model_type": "logistic_regression",
            "backend": self.backend,
            "native_artifact": native_artifact,
            "hyperparameters": {
                "c_reg": self.c_reg,
                "max_iter": self.max_iter,
                "lr": self.lr,
                "seed": self.seed,
            },
            "weights": self.weights,
            "bias": self.bias,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LogisticRegressionModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        hp = data.get("hyperparameters") or {}
        model = cls(
            c_reg=float(hp.get("c_reg", 1.0)),
            max_iter=int(hp.get("max_iter", 600)),
            lr=float(hp.get("lr", 0.08)),
            seed=int(hp.get("seed", 42)),
        )
        model.backend = str(data.get("backend") or "python-adam-l2")
        model.weights = [float(w) for w in data.get("weights") or []]
        model.bias = float(data.get("bias", 0.0))

        native_name = data.get("native_artifact")
        if native_name:
            native_path = path.parent / str(native_name)
            if native_path.exists():
                try:
                    import joblib

                    model._sk_model = joblib.load(native_path)
                except ImportError:
                    pass
        return model
