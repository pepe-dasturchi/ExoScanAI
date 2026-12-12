"""Gradient-Boosted Decision Trees (XGBoost) with second-order gain splitting & scale_pos_weight."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


class _XgbNode:
    __slots__ = ("feature", "threshold", "left", "right", "leaf_weight", "strict_lt")

    def __init__(
        self,
        *,
        feature: int | None = None,
        threshold: float | None = None,
        left: _XgbNode | None = None,
        right: _XgbNode | None = None,
        leaf_weight: float = 0.0,
        strict_lt: bool = False,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.leaf_weight = leaf_weight
        self.strict_lt = strict_lt

    def predict_one(self, row: list[float]) -> float:
        node: _XgbNode = self
        while node.feature is not None and node.threshold is not None:
            go_left = row[node.feature] < node.threshold if node.strict_lt else row[node.feature] <= node.threshold
            nxt = node.left if go_left else node.right
            if nxt is None:
                return node.leaf_weight
            node = nxt
        return node.leaf_weight

    def to_dict(self) -> dict[str, Any]:
        if self.feature is None:
            return {"leaf_weight": self.leaf_weight}
        return {
            "feature": self.feature,
            "threshold": self.threshold,
            "strict_lt": self.strict_lt,
            "left": self.left.to_dict() if self.left else None,
            "right": self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _XgbNode:
        if "feature" not in data or data.get("feature") is None:
            return cls(leaf_weight=float(data.get("leaf_weight", 0.0)))
        left_raw = data.get("left")
        right_raw = data.get("right")
        return cls(
            feature=int(data["feature"]),
            threshold=float(data["threshold"]),
            strict_lt=bool(data.get("strict_lt", False)),
            left=cls.from_dict(left_raw) if isinstance(left_raw, dict) else None,
            right=cls.from_dict(right_raw) if isinstance(right_raw, dict) else None,
        )


class XGBoostModel:
    """XGBoost binary log-loss classifier with scale_pos_weight class imbalance handling."""

    def __init__(
        self,
        *,
        n_estimators: int = 50,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        reg_lambda: float = 1.5,
        min_child_weight: float = 1.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.seed = seed
        self.base_score: float = 0.0
        self.tree_scale: float = learning_rate
        self.trees: list[_XgbNode] = []
        self.feature_importances: list[float] = []
        self.backend: str = "python-xgb"
        self._xgb_model: Any = None
        self._xgb_booster: Any = None

    def fit(self, x_train: list[list[float]], y_train: list[int]) -> XGBoostModel:
        if not x_train:
            raise ValueError("Empty training set")

        n_pos = max(1, sum(y_train))
        n_neg = max(1, len(y_train) - n_pos)
        scale_pos_weight = n_neg / n_pos

        try:
            import numpy as np
            import xgboost as xgb

            clf = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                reg_lambda=self.reg_lambda,
                min_child_weight=self.min_child_weight,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                scale_pos_weight=scale_pos_weight,
                base_score=0.5,
                eval_metric="aucpr",
                random_state=self.seed,
                n_jobs=-1,
            )
            clf.fit(np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=int))
            self._xgb_model = clf
            self._xgb_booster = clf.get_booster()
            self.feature_importances = [float(v) for v in clf.feature_importances_]
            booster_dumps = self._xgb_booster.get_dump(dump_format="json")
            self.trees = [self._from_xgb_json(json.loads(raw_tree)) for raw_tree in booster_dumps]
            self.base_score = 0.0
            self.tree_scale = 1.0
            self.backend = "xgboost"
            return self
        except ImportError:
            pass

        n = len(x_train)
        d = len(x_train[0])
        sample_weights = [scale_pos_weight if y == 1 else 1.0 for y in y_train]

        self.base_score = 0.0
        raw_preds = [self.base_score] * n
        self.trees = []
        imp = [0.0] * d

        def _build_xgb_tree(
            idxs: list[int], grad: list[float], hess: list[float], depth: int
        ) -> _XgbNode:
            g_tot = sum(grad[i] for i in idxs)
            h_tot = sum(hess[i] for i in idxs)
            leaf_w = -g_tot / (h_tot + self.reg_lambda)
            if depth >= self.max_depth or len(idxs) < 4:
                return _XgbNode(leaf_weight=leaf_w)

            parent_score = (g_tot * g_tot) / (h_tot + self.reg_lambda)
            best_gain = 0.0
            best_feat: int | None = None
            best_thr: float | None = None
            best_left: list[int] = []
            best_right: list[int] = []

            for f in range(d):
                sorted_idx = sorted(idxs, key=lambda idx: x_train[idx][f])
                g_l = 0.0
                h_l = 0.0
                step = max(1, len(sorted_idx) // 28)
                for pos in range(0, len(sorted_idx) - 1, step):
                    start_acc = max(0, pos - step + 1)
                    for k in range(start_acc, pos + 1):
                        ik = sorted_idx[k]
                        g_l += grad[ik]
                        h_l += hess[ik]
                    g_r = g_tot - g_l
                    h_r = h_tot - h_l
                    if h_l < self.min_child_weight or h_r < self.min_child_weight:
                        continue
                    v_cur = x_train[sorted_idx[pos]][f]
                    v_next = x_train[sorted_idx[pos + 1]][f]
                    if v_cur == v_next:
                        continue
                    gain = 0.5 * (
                        (g_l * g_l) / (h_l + self.reg_lambda)
                        + (g_r * g_r) / (h_r + self.reg_lambda)
                        - parent_score
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = f
                        best_thr = 0.5 * (v_cur + v_next)
                        best_left = sorted_idx[: pos + 1]
                        best_right = sorted_idx[pos + 1 :]

            if best_feat is None or best_thr is None:
                return _XgbNode(leaf_weight=leaf_w)

            imp[best_feat] += best_gain
            return _XgbNode(
                feature=best_feat,
                threshold=best_thr,
                left=_build_xgb_tree(best_left, grad, hess, depth + 1),
                right=_build_xgb_tree(best_right, grad, hess, depth + 1),
                leaf_weight=leaf_w,
            )

        all_indices = list(range(n))
        for _ in range(self.n_estimators):
            grad: list[float] = []
            hess: list[float] = []
            for i in range(n):
                p = _sigmoid(raw_preds[i])
                sw = sample_weights[i]
                grad.append((p - y_train[i]) * sw)
                hess.append(max(1e-6, p * (1.0 - p) * sw))

            tree = _build_xgb_tree(all_indices, grad, hess, 0)
            self.trees.append(tree)
            for i in range(n):
                raw_preds[i] += self.learning_rate * tree.predict_one(x_train[i])

        imp_sum = sum(imp)
        self.feature_importances = [v / imp_sum for v in imp] if imp_sum > 0 else [1.0 / d] * d
        self.tree_scale = self.learning_rate
        self.backend = "python-second-order-xgb"
        return self

    def predict_scores(self, x: list[list[float]]) -> list[float]:
        if not x:
            return []
        if self._xgb_model is not None:
            import numpy as np

            probs = self._xgb_model.predict_proba(np.asarray(x, dtype=float))[:, 1]
            return [float(p) for p in probs]
        if self._xgb_booster is not None:
            import numpy as np
            import xgboost as xgb

            probs = self._xgb_booster.predict(xgb.DMatrix(np.asarray(x, dtype=float)))
            return [float(p) for p in probs]
        scale = self.tree_scale
        base = self.base_score
        trees = self.trees
        out: list[float] = []
        for row in x:
            margin = base + scale * sum(tree.predict_one(row) for tree in trees)
            out.append(_sigmoid(margin))
        return out

    @classmethod
    def _from_xgb_json(cls, node_dict: dict[str, Any]) -> _XgbNode:
        if "leaf" in node_dict and "split" not in node_dict:
            return _XgbNode(leaf_weight=float(node_dict["leaf"]), strict_lt=True)
        split_raw = str(node_dict["split"])
        feat_idx = int(split_raw[1:]) if split_raw.startswith("f") and split_raw[1:].isdigit() else int(split_raw)
        children = {int(c["nodeid"]): c for c in (node_dict.get("children") or [])}
        yes_id = int(node_dict["yes"])
        no_id = int(node_dict["no"])
        left_dict = children.get(yes_id)
        right_dict = children.get(no_id)
        return _XgbNode(
            feature=feat_idx,
            threshold=float(node_dict["split_condition"]),
            strict_lt=True,
            left=cls._from_xgb_json(left_dict) if left_dict is not None else None,
            right=cls._from_xgb_json(right_dict) if right_dict is not None else None,
        )

    def save(self, path: Path) -> None:
        native_artifact: str | None = None
        if self._xgb_booster is not None:
            native_path = path.with_suffix(".ubj")
            self._xgb_booster.save_model(str(native_path))
            native_artifact = native_path.name

        payload = {
            "model_type": "xgboost",
            "backend": self.backend,
            "native_artifact": native_artifact,
            "hyperparameters": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "learning_rate": self.learning_rate,
                "reg_lambda": self.reg_lambda,
                "min_child_weight": self.min_child_weight,
                "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree,
                "seed": self.seed,
            },
            "base_score": self.base_score,
            "tree_scale": self.tree_scale,
            "feature_importances": self.feature_importances,
            "num_trees": len(self.trees),
            "trees": [t.to_dict() for t in self.trees],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> XGBoostModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        hp = data.get("hyperparameters") or {}
        model = cls(
            n_estimators=int(hp.get("n_estimators", 50)),
            max_depth=int(hp.get("max_depth", 4)),
            learning_rate=float(hp.get("learning_rate", 0.1)),
            reg_lambda=float(hp.get("reg_lambda", 1.5)),
            min_child_weight=float(hp.get("min_child_weight", 1.0)),
            subsample=float(hp.get("subsample", 0.85)),
            colsample_bytree=float(hp.get("colsample_bytree", 0.85)),
            seed=int(hp.get("seed", 42)),
        )
        model.backend = str(data.get("backend") or "python-second-order-xgb")
        model.base_score = float(data.get("base_score", 0.0))
        model.tree_scale = float(data["tree_scale"]) if "tree_scale" in data else model.learning_rate
        model.feature_importances = [float(v) for v in data.get("feature_importances") or []]
        model.trees = [_XgbNode.from_dict(t) for t in data.get("trees") or []]

        native_name = data.get("native_artifact")
        if native_name:
            native_path = path.parent / str(native_name)
            if native_path.exists():
                try:
                    import xgboost as xgb

                    model._xgb_booster = xgb.Booster(model_file=str(native_path))
                except ImportError:
                    pass
        return model
