"""Train-only median imputation and z-score scaling to prevent preprocessing leakage."""

from __future__ import annotations

import math
from statistics import median
from typing import Any

from ml.data.labeling import TABULAR_PHYSICAL_FEATURES


class TabularFeatureTransformer:
    """Fits medians and standard deviations strictly on the training split."""

    def __init__(self, feature_names: tuple[str, ...] = TABULAR_PHYSICAL_FEATURES) -> None:
        self.feature_names = list(feature_names)
        self.medians: list[float] = []
        self.means: list[float] = []
        self.stds: list[float] = []

    def fit(self, records: list[Any]) -> TabularFeatureTransformer:
        self.medians = []
        self.means = []
        self.stds = []

        for name in self.feature_names:
            vals = [
                float(getattr(r, name))
                for r in records
                if getattr(r, name) is not None and math.isfinite(float(getattr(r, name)))
            ]
            med = float(median(vals)) if vals else 0.0
            filled = [
                float(getattr(r, name))
                if (getattr(r, name) is not None and math.isfinite(float(getattr(r, name))))
                else med
                for r in records
            ]
            mean_v = sum(filled) / max(1, len(filled))
            var_v = sum((x - mean_v) ** 2 for x in filled) / max(1, len(filled))
            std_v = math.sqrt(var_v)
            if std_v < 1e-8:
                std_v = 1.0
            self.medians.append(med)
            self.means.append(mean_v)
            self.stds.append(std_v)
        return self

    def transform(self, records: list[Any], *, standardize: bool = True) -> list[list[float]]:
        feature_dicts = [
            {name: getattr(r, name, None) for name in self.feature_names}
            for r in records
        ]
        rows, _ = self.transform_feature_dicts(feature_dicts, standardize=standardize)
        return rows

    def transform_feature_dicts(
        self,
        feature_dicts: list[dict[str, float | int | None]],
        *,
        standardize: bool = True,
    ) -> tuple[list[list[float]], list[list[str]]]:
        if not self.medians:
            raise RuntimeError("Transformer must be fit on training data before transform()")
        rows: list[list[float]] = []
        imputed_per_row: list[list[str]] = []
        for row_dict in feature_dicts:
            vec: list[float] = []
            imputed: list[str] = []
            for idx, name in enumerate(self.feature_names):
                raw = row_dict.get(name)
                is_valid = False
                numeric_val = 0.0
                if raw is not None:
                    try:
                        numeric_val = float(raw)
                        is_valid = math.isfinite(numeric_val)
                    except (TypeError, ValueError):
                        is_valid = False
                if is_valid:
                    val = numeric_val
                else:
                    val = self.medians[idx]
                    imputed.append(name)
                if standardize:
                    val = (val - self.means[idx]) / self.stds[idx]
                vec.append(val)
            rows.append(vec)
            imputed_per_row.append(imputed)
        return rows, imputed_per_row

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "feature_names": self.feature_names,
            "medians": self.medians,
            "means": self.means,
            "stds": self.stds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TabularFeatureTransformer:
        names = tuple(str(n) for n in data["feature_names"])
        tf = cls(feature_names=names)
        tf.medians = [float(v) for v in data["medians"]]
        tf.means = [float(v) for v in data["means"]]
        tf.stds = [float(v) if float(v) >= 1e-8 else 1.0 for v in data["stds"]]
        if not (len(tf.feature_names) == len(tf.medians) == len(tf.means) == len(tf.stds)):
            raise ValueError("Invalid tabular transformer artifact: mismatched vector lengths")
        return tf

    def save(self, path: Any) -> None:
        import json
        from pathlib import Path

        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Any) -> TabularFeatureTransformer:
        import json
        from pathlib import Path

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

