"""Evaluation metrics, PR-AUC, calibration diagnostics, and bootstrap uncertainty estimation."""

from __future__ import annotations

import math
import random
from typing import Any


def confusion_counts(y_true: list[int], y_pred: list[int]) -> dict[str, int]:
    """Compute TP, FP, TN, FN counts."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred, strict=True):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def precision_recall_f1(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    counts = confusion_counts(y_true, y_pred)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def precision_recall_curve_and_auc(
    y_true: list[int], y_scores: list[float]
) -> tuple[list[float], list[float], float]:
    """Compute Precision-Recall curve and Average Precision (PR-AUC) step integral."""
    total_pos = sum(y_true)
    if total_pos == 0 or not y_true:
        return [1.0, 0.0], [0.0, 1.0], 0.0

    paired = sorted(zip(y_scores, y_true, strict=True), key=lambda p: p[0], reverse=True)
    precisions: list[float] = [1.0]
    recalls: list[float] = [0.0]
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0

    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        prec = tp / (tp + fp)
        rec = tp / total_pos
        if label == 1:
            ap += prec * (rec - prev_recall)
            prev_recall = rec
        precisions.append(prec)
        recalls.append(rec)

    return precisions, recalls, ap


def roc_auc_score(y_true: list[int], y_scores: list[float]) -> float:
    """Compute ROC-AUC via trapezoidal rank integration."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    paired = sorted(zip(y_scores, y_true, strict=True), key=lambda p: p[0], reverse=True)
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auc = 0.0
    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / n_pos
        fpr = fp / n_neg
        auc += 0.5 * (tpr + prev_tpr) * (fpr - prev_fpr)
        prev_tpr = tpr
        prev_fpr = fpr
    return auc


def calibration_diagnostics(
    y_true: list[int], y_scores: list[float], n_bins: int = 10
) -> dict[str, Any]:
    """Compute Brier score, Log Loss, and Expected Calibration Error (ECE)."""
    if not y_true:
        return {"brier_score": 0.0, "ece": 0.0, "log_loss": 0.0}
    n = len(y_true)
    brier = sum((s - y) ** 2 for s, y in zip(y_scores, y_true, strict=True)) / n
    logloss = (
        -sum(
            y * math.log(max(s, 1e-6)) + (1 - y) * math.log(max(1.0 - s, 1e-6))
            for s, y in zip(y_scores, y_true, strict=True)
        )
        / n
    )
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = [
            (s, y)
            for s, y in zip(y_scores, y_true, strict=True)
            if (lo <= s < hi) or (b == n_bins - 1 and s == 1.0)
        ]
        if not in_bin:
            continue
        avg_conf = sum(s for s, _ in in_bin) / len(in_bin)
        emp_freq = sum(y for _, y in in_bin) / len(in_bin)
        ece += (len(in_bin) / n) * abs(avg_conf - emp_freq)
    return {
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "log_loss": round(logloss, 4),
    }


def fit_platt_calibrator(y_val: list[int], val_scores: list[float]) -> tuple[float, float]:
    """Fit logistic (Platt) recalibration parameters (coef, intercept) strictly on Validation split."""
    if not y_val or len(set(y_val)) < 2:
        return 1.0, 0.0
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        logits = np.array(
            [math.log(min(max(s, 1e-5), 1.0 - 1e-5) / (1.0 - min(max(s, 1e-5), 1.0 - 1e-5))) for s in val_scores],
            dtype=float,
        ).reshape(-1, 1)
        lr = LogisticRegression(C=10.0, max_iter=500, random_state=42)
        lr.fit(logits, np.asarray(y_val, dtype=int))
        return float(lr.coef_[0][0]), float(lr.intercept_[0])
    except ImportError:
        return 1.0, 0.0


def apply_platt_calibrator(scores: list[float], coef: float, intercept: float) -> list[float]:
    """Apply fitted Platt logistic transform to uncalibrated ranking scores."""
    out: list[float] = []
    for s in scores:
        p = min(max(float(s), 1e-5), 1.0 - 1e-5)
        z = coef * math.log(p / (1.0 - p)) + intercept
        if z >= 0:
            out.append(1.0 / (1.0 + math.exp(-min(z, 60.0))))
        else:
            ez = math.exp(max(z, -60.0))
            out.append(ez / (1.0 + ez))
    return out


def select_threshold_on_validation(
    y_val: list[int], val_scores: list[float]
) -> float:
    """Choose classification threshold maximizing F1 strictly on the Validation split."""
    if not val_scores:
        return 0.5
    candidates = sorted(set(val_scores))
    if len(candidates) > 60:
        step = max(1, len(candidates) // 60)
        candidates = candidates[::step]

    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        preds = [1 if s >= thr else 0 for s in val_scores]
        f1 = precision_recall_f1(y_val, preds)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def bootstrap_metric_uncertainty(
    y_true: list[int],
    y_scores: list[float],
    threshold: float,
    *,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Stratified bootstrap 95% confidence intervals for Precision, Recall, F1, and PR-AUC."""
    pos_idx = [i for i, y in enumerate(y_true) if y == 1]
    neg_idx = [i for i, y in enumerate(y_true) if y == 0]
    if not pos_idx or not neg_idx:
        return {}

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {
        "precision": [],
        "recall": [],
        "f1": [],
        "pr_auc": [],
    }

    for _ in range(n_bootstrap):
        b_pos = [rng.choice(pos_idx) for _ in range(len(pos_idx))]
        b_neg = [rng.choice(neg_idx) for _ in range(len(neg_idx))]
        b_idx = b_pos + b_neg
        yb = [y_true[i] for i in b_idx]
        sb = [y_scores[i] for i in b_idx]
        pb = [1 if s >= threshold else 0 for s in sb]
        prf = precision_recall_f1(yb, pb)
        _, _, ap = precision_recall_curve_and_auc(yb, sb)
        samples["precision"].append(prf["precision"])
        samples["recall"].append(prf["recall"])
        samples["f1"].append(prf["f1"])
        samples["pr_auc"].append(ap)

    summary: dict[str, dict[str, float]] = {}
    for metric, vals in samples.items():
        vals_sorted = sorted(vals)
        mean_v = sum(vals_sorted) / len(vals_sorted)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals_sorted) / len(vals_sorted))
        lo = vals_sorted[int(0.025 * len(vals_sorted))]
        hi = vals_sorted[min(len(vals_sorted) - 1, int(0.975 * len(vals_sorted)))]
        summary[metric] = {
            "mean": round(mean_v, 4),
            "std": round(std_v, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
        }
    return summary


def evaluate_predictions(
    *,
    y_true: list[int],
    y_scores: list[float],
    threshold: float,
    compute_uncertainty: bool = True,
    calibration_bins: int = 10,
) -> dict[str, Any]:
    """Compute complete classification, PR-AUC, ROC-AUC, confusion matrix, and CI metrics."""
    y_pred = [1 if s >= threshold else 0 for s in y_scores]
    prf = precision_recall_f1(y_true, y_pred)
    cm = confusion_counts(y_true, y_pred)
    precs, recs, pr_auc = precision_recall_curve_and_auc(y_true, y_scores)
    roc_auc = roc_auc_score(y_true, y_scores)
    cal = calibration_diagnostics(y_true, y_scores, n_bins=calibration_bins)

    if len(precs) > 80:
        step = max(1, len(precs) // 80)
        precs = precs[::step]
        recs = recs[::step]

    uncertainty = (
        bootstrap_metric_uncertainty(y_true, y_scores, threshold)
        if compute_uncertainty
        else {}
    )

    return {
        "threshold": round(threshold, 4),
        "precision": round(prf["precision"], 4),
        "recall": round(prf["recall"], 4),
        "f1": round(prf["f1"], 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm,
        "calibration": cal,
        "uncertainty_ci95": uncertainty,
        "pr_curve": {
            "precision": [round(p, 4) for p in precs],
            "recall": [round(r, 4) for r in recs],
        },
    }
