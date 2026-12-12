"""Class-balanced Random Forest classifier for KOI transit vs false-positive classification."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


class _CartNode:
    __slots__ = ("feature", "threshold", "left", "right", "prob")

    def __init__(
        self,
        *,
        feature: int | None = None,
        threshold: float | None = None,
        left: _CartNode | None = None,
        right: _CartNode | None = None,
        prob: float = 0.5,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.prob = prob

    def predict_one(self, row: list[float]) -> float:
        node: _CartNode = self
        while node.feature is not None and node.threshold is not None:
            nxt = node.left if row[node.feature] <= node.threshold else node.right
            if nxt is None:
                return node.prob
            node = nxt
        return node.prob

    def to_dict(self) -> dict[str, Any]:
        if self.feature is None:
            return {"prob": self.prob}
        return {
            "feature": self.feature,
            "threshold": self.threshold,
            "left": self.left.to_dict() if self.left else None,
            "right": self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _CartNode:
        if "feature" not in data or data.get("feature") is None:
            return cls(prob=float(data.get("prob", 0.5)))
        left_raw = data.get("left")
        right_raw = data.get("right")
        return cls(
            feature=int(data["feature"]),
            threshold=float(data["threshold"]),
            left=cls.from_dict(left_raw) if isinstance(left_raw, dict) else None,
            right=cls.from_dict(right_raw) if isinstance(right_raw, dict) else None,
        )


class RandomForestModel:
    """Balanced Random Forest using scikit-learn when available or pure-Python CART ensemble."""

    def __init__(
        self,
        *,
        n_estimators: int = 40,
        max_depth: int = 6,
        min_samples_leaf: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.trees: list[_CartNode] = []
        self.feature_importances: list[float] = []
        self.backend: str = "python-rf"
        self._sk_model: Any = None

    def fit(self, x_train: list[list[float]], y_train: list[int]) -> RandomForestModel:
        if not x_train:
            raise ValueError("Empty training set")
        try:
            import numpy as np
            from sklearn.ensemble import RandomForestClassifier

            clf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                class_weight="balanced_subsample",
                random_state=self.seed,
                n_jobs=-1,
            )
            clf.fit(np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=int))
            self._sk_model = clf
            self.feature_importances = [float(v) for v in clf.feature_importances_]
            self.trees = [self._from_sklearn_tree(est.tree_) for est in clf.estimators_]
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
        weights = [w_pos if y == 1 else w_neg for y in y_train]

        rng = random.Random(self.seed)
        m_try = max(1, int(math.sqrt(d)))
        self.trees = []
        imp = [0.0] * d

        def _weighted_prob(idxs: list[int]) -> float:
            wp = sum(weights[i] for i in idxs if y_train[i] == 1)
            wt = sum(weights[i] for i in idxs)
            return wp / wt if wt > 0 else 0.5

        def _gini(wp: float, wn: float) -> float:
            tot = wp + wn
            if tot <= 0:
                return 0.0
            p1 = wp / tot
            p0 = wn / tot
            return 1.0 - p1 * p1 - p0 * p0

        def _build_tree(idxs: list[int], depth: int) -> _CartNode:
            p = _weighted_prob(idxs)
            if depth >= self.max_depth or len(idxs) < 2 * self.min_samples_leaf or p <= 1e-6 or p >= 1 - 1e-6:
                return _CartNode(prob=p)

            tot_wp = sum(weights[i] for i in idxs if y_train[i] == 1)
            tot_wn = sum(weights[i] for i in idxs if y_train[i] == 0)
            parent_gini = _gini(tot_wp, tot_wn)

            best_gain = 0.0
            best_feat: int | None = None
            best_thr: float | None = None
            best_left: list[int] = []
            best_right: list[int] = []

            feats = rng.sample(range(d), min(m_try, d))
            for f in feats:
                sorted_idx = sorted(idxs, key=lambda idx: x_train[idx][f])
                l_wp = 0.0
                l_wn = 0.0
                step = max(1, len(sorted_idx) // 24)
                for pos in range(0, len(sorted_idx) - 1, step):
                    start_acc = max(0, pos - step + 1)
                    for k in range(start_acc, pos + 1):
                        idx_k = sorted_idx[k]
                        if y_train[idx_k] == 1:
                            l_wp += weights[idx_k]
                        else:
                            l_wn += weights[idx_k]
                    n_left = pos + 1
                    n_right = len(sorted_idx) - n_left
                    if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                        continue
                    v_cur = x_train[sorted_idx[pos]][f]
                    v_next = x_train[sorted_idx[pos + 1]][f]
                    if v_cur == v_next:
                        continue
                    r_wp = tot_wp - l_wp
                    r_wn = tot_wn - l_wn
                    tot_w = tot_wp + tot_wn
                    w_l = l_wp + l_wn
                    w_r = r_wp + r_wn
                    gain = parent_gini - (w_l / tot_w) * _gini(l_wp, l_wn) - (w_r / tot_w) * _gini(r_wp, r_wn)
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = f
                        best_thr = 0.5 * (v_cur + v_next)
                        best_left = sorted_idx[:n_left]
                        best_right = sorted_idx[n_left:]

            if best_feat is None or best_thr is None:
                return _CartNode(prob=p)

            imp[best_feat] += best_gain * len(idxs)
            return _CartNode(
                feature=best_feat,
                threshold=best_thr,
                left=_build_tree(best_left, depth + 1),
                right=_build_tree(best_right, depth + 1),
                prob=p,
            )

        for _ in range(self.n_estimators):
            boot = [rng.randrange(n) for _ in range(n)]
            self.trees.append(_build_tree(boot, 0))

        imp_sum = sum(imp)
        self.feature_importances = [v / imp_sum for v in imp] if imp_sum > 0 else [1.0 / d] * d
        self.backend = "python-cart-rf"
        return self

    def predict_scores(self, x: list[list[float]]) -> list[float]:
        if not x:
            return []
        if self._sk_model is not None:
            import numpy as np

            probs = self._sk_model.predict_proba(np.asarray(x, dtype=float))[:, 1]
            return [float(p) for p in probs]
        trees = self.trees
        n_trees = len(trees)
        return [sum(tree.predict_one(row) for tree in trees) / n_trees for row in x]

    def predict_scores_with_uncertainty(
        self, x: list[list[float]], *, threshold: float = 0.5
    ) -> list[dict[str, Any]]:
        """Return mean score plus tree-level dispersion, 95% ensemble interval, and vote agreement."""
        out: list[dict[str, Any]] = []
        if self._sk_model is not None:
            import numpy as np

            x_arr = np.asarray(x, dtype=float)
            tree_probs_matrix = [
                est.predict_proba(x_arr)[:, 1].tolist() for est in self._sk_model.estimators_
            ]
            for row_idx in range(len(x)):
                tree_probs = [float(col[row_idx]) for col in tree_probs_matrix]
                out.append(self._summarize_tree_votes(tree_probs, threshold=threshold))
            return out

        trees = self.trees
        for row in x:
            tree_probs = [tree.predict_one(row) for tree in trees]
            out.append(self._summarize_tree_votes(tree_probs, threshold=threshold))
        return out

    @staticmethod
    def _summarize_tree_votes(tree_probs: list[float], *, threshold: float) -> dict[str, Any]:
        if not tree_probs:
            return {
                "score": 0.5,
                "ensemble_std": 0.0,
                "ensemble_ci95": [0.5, 0.5],
                "ensemble_agreement": 1.0,
                "n_estimators": 0,
            }
        n_trees = len(tree_probs)
        mean_score = sum(tree_probs) / n_trees
        var = sum((p - mean_score) ** 2 for p in tree_probs) / max(1, n_trees - 1)
        std_val = math.sqrt(max(0.0, var))
        sorted_probs = sorted(tree_probs)
        lo_idx = min(n_trees - 1, max(0, int(0.025 * (n_trees - 1))))
        hi_idx = min(n_trees - 1, max(0, int(0.975 * (n_trees - 1))))
        pos_votes = sum(1 for p in tree_probs if p >= threshold)
        neg_votes = n_trees - pos_votes
        majority = pos_votes if mean_score >= threshold else neg_votes
        agreement = majority / n_trees
        return {
            "score": float(mean_score),
            "ensemble_std": round(std_val, 6),
            "ensemble_ci95": [round(sorted_probs[lo_idx], 6), round(sorted_probs[hi_idx], 6)],
            "ensemble_agreement": round(agreement, 4),
            "n_estimators": n_trees,
        }

    @classmethod
    def _from_sklearn_tree(cls, tree: Any) -> _CartNode:
        def _convert(node_id: int) -> _CartNode:
            counts = tree.value[node_id][0]
            tot = float(sum(counts))
            prob = (
                float(counts[1] / tot)
                if (len(counts) > 1 and tot > 0.0)
                else (1.0 if len(counts) == 1 else 0.5)
            )
            feat = int(tree.feature[node_id])
            if feat < 0:
                return _CartNode(prob=prob)
            return _CartNode(
                feature=feat,
                threshold=float(tree.threshold[node_id]),
                left=_convert(int(tree.children_left[node_id])),
                right=_convert(int(tree.children_right[node_id])),
                prob=prob,
            )

        return _convert(0)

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
            "model_type": "random_forest",
            "backend": self.backend,
            "native_artifact": native_artifact,
            "hyperparameters": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "min_samples_leaf": self.min_samples_leaf,
                "seed": self.seed,
            },
            "feature_importances": self.feature_importances,
            "num_trees": len(self.trees),
            "trees": [t.to_dict() for t in self.trees],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RandomForestModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        hp = data.get("hyperparameters") or {}
        model = cls(
            n_estimators=int(hp.get("n_estimators", 40)),
            max_depth=int(hp.get("max_depth", 6)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 3)),
            seed=int(hp.get("seed", 42)),
        )
        model.backend = str(data.get("backend") or "python-cart-rf")
        model.feature_importances = [float(v) for v in data.get("feature_importances") or []]
        model.trees = [_CartNode.from_dict(t) for t in data.get("trees") or []]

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
