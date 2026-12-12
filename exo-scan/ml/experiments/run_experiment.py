"""Reproducible multi-track ML experiment runner for EXO-SCAN.

Reads configuration strictly from `baseline_config.yaml`, builds star-disjoint splits,
trains & tunes models strictly on Train/Validation, evaluates once on held-out Test,
validates pre-save/post-load serialization parity, logs calibration diagnostics,
and evaluates zero-shot cross-mission generalization on an independent NASA TESS cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "backend"))

from ml.data.labeling import (
    BLS_PHOTOMETRIC_FEATURES,
    LABELING_POLICY,
    TABULAR_PHYSICAL_FEATURES,
    TESS_LABELING_POLICY,
    KoiRecord,
)
from ml.data.nasa_koi_cohort import (
    build_real_lightcurve_cnn_cohort,
    fetch_nasa_koi_catalog,
)
from ml.data.splitting import SplitDatasets, stratified_group_split
from ml.data.tess_toi_cohort import (
    build_real_tess_lightcurve_cohort,
    fetch_nasa_tess_toi_cohort,
)
from ml.evaluation.metrics import (
    apply_platt_calibrator,
    bootstrap_metric_uncertainty,
    calibration_diagnostics,
    evaluate_predictions,
    fit_platt_calibrator,
    precision_recall_curve_and_auc,
    select_threshold_on_validation,
)
from ml.models.cnn_1d import OneDCNNModel
from ml.models.logistic_regression import LogisticRegressionModel
from ml.models.random_forest import RandomForestModel
from ml.models.tabular_preprocess import TabularFeatureTransformer
from ml.models.xgboost_model import XGBoostModel
from ml.preprocessing.cnn_representations import CANONICAL_CNN_PREPROCESSING_SPEC


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    if not a and not b:
        return 0.0
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _collect_environment() -> dict[str, Any]:
    pkgs = ["numpy", "scipy", "scikit-learn", "xgboost", "torch", "astropy", "pandas", "pyyaml", "joblib"]
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    git_sha = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT.parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            git_sha = res.stdout.strip()
    except Exception:
        git_sha = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_head": git_sha,
        "packages": versions,
    }


def _evaluate_with_calibration(
    *,
    y_val: list[int],
    val_scores: list[float],
    y_test: list[int],
    test_scores: list[float],
    calibration_bins: int,
    bootstrap_samples: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select threshold & fit Platt recalibrator on Val; compute uncalibrated & calibrated Test metrics."""
    raw_thr = select_threshold_on_validation(y_val, val_scores)
    raw_eval = evaluate_predictions(
        y_true=y_test,
        y_scores=test_scores,
        threshold=raw_thr,
        compute_uncertainty=False,
        calibration_bins=calibration_bins,
    )
    raw_eval["uncertainty_ci95"] = bootstrap_metric_uncertainty(
        y_test, test_scores, raw_thr, n_bootstrap=bootstrap_samples, seed=seed
    )

    platt_coef, platt_intercept = fit_platt_calibrator(y_val, val_scores)
    cal_val_scores = apply_platt_calibrator(val_scores, platt_coef, platt_intercept)
    cal_test_scores = apply_platt_calibrator(test_scores, platt_coef, platt_intercept)
    cal_thr = select_threshold_on_validation(y_val, cal_val_scores)
    cal_metrics = calibration_diagnostics(y_test, cal_test_scores, n_bins=calibration_bins)
    cal_eval = evaluate_predictions(
        y_true=y_test,
        y_scores=cal_test_scores,
        threshold=cal_thr,
        compute_uncertainty=False,
        calibration_bins=calibration_bins,
    )

    platt_payload = {
        "coef": round(platt_coef, 6),
        "intercept": round(platt_intercept, 6),
        "calibrated_threshold": round(cal_thr, 4),
        "raw_test_calibration": raw_eval["calibration"],
        "platt_test_calibration": cal_metrics,
        "platt_test_f1": cal_eval["f1"],
        "platt_test_precision": cal_eval["precision"],
        "platt_test_recall": cal_eval["recall"],
    }
    raw_eval["platt_calibration"] = platt_payload
    return raw_eval, platt_payload


def _run_tabular_suite(
    splits: SplitDatasets,
    *,
    feature_names: tuple[str, ...],
    transformer_filename: str,
    prefix: str,
    artifact_dir: Path,
    cfg: dict[str, Any],
    seed: int,
    logger: logging.Logger,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Train & tune LR, RF, and XGBoost on a given feature set and star-grouped split."""
    transformer = TabularFeatureTransformer(feature_names=feature_names).fit(splits.train)
    transformer.save(artifact_dir / transformer_filename)

    x_tr_std = transformer.transform(splits.train, standardize=True)
    x_va_std = transformer.transform(splits.val, standardize=True)
    x_te_std = transformer.transform(splits.test, standardize=True)

    x_tr_raw = transformer.transform(splits.train, standardize=False)
    x_va_raw = transformer.transform(splits.val, standardize=False)
    x_te_raw = transformer.transform(splits.test, standardize=False)

    y_tr = [r.label for r in splits.train]
    y_va = [r.label for r in splits.val]
    y_te = [r.label for r in splits.test]

    models_cfg = cfg.get("models", {})
    eval_cfg = cfg.get("evaluation", {})
    cal_bins = int(eval_cfg.get("calibration_bins", 15))
    n_boot = int(eval_cfg.get("bootstrap_samples", 500))

    models_report: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}
    platt_params: dict[str, Any] = {}
    parity_diffs: dict[str, float] = {}

    lr_cfg = models_cfg.get("logistic_regression", {})
    c_grid = [float(v) for v in lr_cfg.get("c_grid", [0.1, 1.0, 5.0])]
    lr_max_iter = int(lr_cfg.get("max_iter", 1000))
    best_lr: tuple[float, LogisticRegressionModel, dict[str, Any]] | None = None
    for c_reg in c_grid:
        m = LogisticRegressionModel(c_reg=c_reg, max_iter=lr_max_iter, seed=seed).fit(x_tr_std, y_tr)
        _, _, val_ap = precision_recall_curve_and_auc(y_va, m.predict_scores(x_va_std))
        if best_lr is None or val_ap > best_lr[0]:
            best_lr = (val_ap, m, {"c_reg": c_reg, "max_iter": lr_max_iter, "val_pr_auc": round(val_ap, 4)})
    assert best_lr is not None
    lr_model = best_lr[1]
    lr_val_scores = lr_model.predict_scores(x_va_std)
    lr_test_scores = lr_model.predict_scores(x_te_std)
    lr_path = artifact_dir / f"{prefix}logistic_regression.json"
    lr_model.save(lr_path)
    lr_loaded = LogisticRegressionModel.load(lr_path)
    parity_diffs[f"{prefix}logistic_regression"] = _max_abs_diff(
        lr_test_scores[:50], lr_loaded.predict_scores(x_te_std[:50])
    )
    lr_eval, lr_platt = _evaluate_with_calibration(
        y_val=y_va,
        val_scores=lr_val_scores,
        y_test=y_te,
        test_scores=lr_test_scores,
        calibration_bins=cal_bins,
        bootstrap_samples=n_boot,
        seed=seed,
    )
    platt_params["logistic_regression"] = lr_platt
    trained_models["logistic_regression"] = (lr_model, transformer, True, lr_eval["threshold"])
    logger.info(
        "[%slogistic_regression] val_pr_auc=%.4f test_pr_auc=%.4f roc_auc=%.4f brier=%.4f ece=%.4f (platt_brier=%.4f)",
        prefix,
        best_lr[2]["val_pr_auc"],
        lr_eval["pr_auc"],
        lr_eval["roc_auc"],
        lr_eval["calibration"]["brier_score"],
        lr_eval["calibration"]["ece"],
        lr_platt["platt_test_calibration"]["brier_score"],
    )
    models_report["logistic_regression"] = {
        "display_name": "Logistic Regression (Baseline)",
        "backend": lr_model.backend,
        "artifact": lr_path.name,
        "input_representation": f"{len(feature_names)} physical observables (z-scored on Train)",
        "imbalance_strategy": "Inverse class frequency sample weights",
        "selected_hyperparameters": best_lr[2],
        "validation_pr_auc": best_lr[2]["val_pr_auc"],
        "test_metrics": lr_eval,
        "feature_weights": {
            name: round(w, 4) for name, w in zip(feature_names, lr_model.weights, strict=True)
        },
    }

    rf_cfg = models_cfg.get("random_forest", {})
    rf_n_est = int(rf_cfg.get("n_estimators", 200))
    rf_min_leaf = int(rf_cfg.get("min_samples_leaf", 3))
    rf_depths = [int(v) for v in rf_cfg.get("depth_grid", [6, 10, 14])]
    best_rf: tuple[float, RandomForestModel, dict[str, Any]] | None = None
    for depth in rf_depths:
        m = RandomForestModel(
            n_estimators=rf_n_est, max_depth=depth, min_samples_leaf=rf_min_leaf, seed=seed
        ).fit(x_tr_raw, y_tr)
        _, _, val_ap = precision_recall_curve_and_auc(y_va, m.predict_scores(x_va_raw))
        if best_rf is None or val_ap > best_rf[0]:
            best_rf = (
                val_ap,
                m,
                {
                    "max_depth": depth,
                    "n_estimators": rf_n_est,
                    "min_samples_leaf": rf_min_leaf,
                    "val_pr_auc": round(val_ap, 4),
                },
            )
    assert best_rf is not None
    rf_model = best_rf[1]
    rf_val_scores = rf_model.predict_scores(x_va_raw)
    rf_test_scores = rf_model.predict_scores(x_te_raw)
    rf_path = artifact_dir / f"{prefix}random_forest.json"
    rf_model.save(rf_path)
    rf_loaded = RandomForestModel.load(rf_path)
    parity_diffs[f"{prefix}random_forest"] = _max_abs_diff(
        rf_test_scores[:50], rf_loaded.predict_scores(x_te_raw[:50])
    )
    rf_eval, rf_platt = _evaluate_with_calibration(
        y_val=y_va,
        val_scores=rf_val_scores,
        y_test=y_te,
        test_scores=rf_test_scores,
        calibration_bins=cal_bins,
        bootstrap_samples=n_boot,
        seed=seed,
    )
    platt_params["random_forest"] = rf_platt
    trained_models["random_forest"] = (rf_model, transformer, False, rf_eval["threshold"])
    logger.info(
        "[%srandom_forest] val_pr_auc=%.4f test_pr_auc=%.4f roc_auc=%.4f brier=%.4f ece=%.4f (platt_brier=%.4f)",
        prefix,
        best_rf[2]["val_pr_auc"],
        rf_eval["pr_auc"],
        rf_eval["roc_auc"],
        rf_eval["calibration"]["brier_score"],
        rf_eval["calibration"]["ece"],
        rf_platt["platt_test_calibration"]["brier_score"],
    )
    models_report["random_forest"] = {
        "display_name": "Random Forest",
        "backend": rf_model.backend,
        "artifact": rf_path.name,
        "input_representation": f"{len(feature_names)} physical observables (Train median imputed)",
        "imbalance_strategy": "Balanced class weights per bootstrap tree (balanced_subsample)",
        "selected_hyperparameters": best_rf[2],
        "validation_pr_auc": best_rf[2]["val_pr_auc"],
        "test_metrics": rf_eval,
        "feature_importances": {
            name: round(imp, 4)
            for name, imp in zip(feature_names, rf_model.feature_importances, strict=True)
        },
    }

    xgb_cfg = models_cfg.get("xgboost", {})
    xgb_n_est = int(xgb_cfg.get("n_estimators", 300))
    xgb_lrs = [float(v) for v in xgb_cfg.get("lr_grid", [0.03, 0.05])]
    xgb_depths = [int(v) for v in xgb_cfg.get("depth_grid", [4, 6])]
    xgb_reg_lambda = float(xgb_cfg.get("reg_lambda", 1.5))
    xgb_min_child = float(xgb_cfg.get("min_child_weight", 1.0))
    xgb_sub = float(xgb_cfg.get("subsample", 0.85))
    xgb_col = float(xgb_cfg.get("colsample_bytree", 0.85))

    best_xgb: tuple[float, XGBoostModel, dict[str, Any]] | None = None
    for depth in xgb_depths:
        for lr in xgb_lrs:
            m = XGBoostModel(
                n_estimators=xgb_n_est,
                max_depth=depth,
                learning_rate=lr,
                reg_lambda=xgb_reg_lambda,
                min_child_weight=xgb_min_child,
                subsample=xgb_sub,
                colsample_bytree=xgb_col,
                seed=seed,
            ).fit(x_tr_raw, y_tr)
            _, _, val_ap = precision_recall_curve_and_auc(y_va, m.predict_scores(x_va_raw))
            if best_xgb is None or val_ap > best_xgb[0]:
                best_xgb = (
                    val_ap,
                    m,
                    {
                        "max_depth": depth,
                        "learning_rate": lr,
                        "n_estimators": xgb_n_est,
                        "reg_lambda": xgb_reg_lambda,
                        "subsample": xgb_sub,
                        "colsample_bytree": xgb_col,
                        "val_pr_auc": round(val_ap, 4),
                    },
                )
    assert best_xgb is not None
    xgb_model = best_xgb[1]
    xgb_val_scores = xgb_model.predict_scores(x_va_raw)
    xgb_test_scores = xgb_model.predict_scores(x_te_raw)
    xgb_path = artifact_dir / f"{prefix}xgboost.json"
    xgb_model.save(xgb_path)
    xgb_loaded = XGBoostModel.load(xgb_path)
    parity_diffs[f"{prefix}xgboost"] = _max_abs_diff(
        xgb_test_scores[:50], xgb_loaded.predict_scores(x_te_raw[:50])
    )
    xgb_eval, xgb_platt = _evaluate_with_calibration(
        y_val=y_va,
        val_scores=xgb_val_scores,
        y_test=y_te,
        test_scores=xgb_test_scores,
        calibration_bins=cal_bins,
        bootstrap_samples=n_boot,
        seed=seed,
    )
    platt_params["xgboost"] = xgb_platt
    trained_models["xgboost"] = (xgb_model, transformer, False, xgb_eval["threshold"])
    logger.info(
        "[%sxgboost] val_pr_auc=%.4f test_pr_auc=%.4f roc_auc=%.4f brier=%.4f ece=%.4f (platt_brier=%.4f)",
        prefix,
        best_xgb[2]["val_pr_auc"],
        xgb_eval["pr_auc"],
        xgb_eval["roc_auc"],
        xgb_eval["calibration"]["brier_score"],
        xgb_eval["calibration"]["ece"],
        xgb_platt["platt_test_calibration"]["brier_score"],
    )
    models_report["xgboost"] = {
        "display_name": "XGBoost",
        "backend": xgb_model.backend,
        "artifact": xgb_path.name,
        "input_representation": f"{len(feature_names)} physical observables (Train median imputed)",
        "imbalance_strategy": f"scale_pos_weight = {round((len(y_tr) - sum(y_tr)) / max(1, sum(y_tr)), 3)}",
        "selected_hyperparameters": best_xgb[2],
        "validation_pr_auc": best_xgb[2]["val_pr_auc"],
        "test_metrics": xgb_eval,
        "feature_importances": {
            name: round(imp, 4)
            for name, imp in zip(feature_names, xgb_model.feature_importances, strict=True)
        },
    }

    platt_file = artifact_dir / f"{prefix}platt_calibrators.json"
    platt_file.write_text(json.dumps(platt_params, indent=2), encoding="utf-8")

    return (
        {
            "split_summary": splits.summary(),
            "feature_names": list(feature_names),
            "tabular_transformer_artifact": transformer_filename,
            "platt_calibrators_artifact": platt_file.name,
            "models": models_report,
        },
        trained_models,
        parity_diffs,
    )


def _run_lightcurve_cohort_experiment(
    lc_examples: list[Any],
    koi_by_name: dict[str, KoiRecord],
    *,
    artifact_dir: Path,
    cfg: dict[str, Any],
    seed: int,
    logger: logging.Logger,
) -> tuple[dict[str, Any], OneDCNNModel, float, dict[str, float], SplitDatasets]:
    """Compare upgraded PyTorch 1D-CNN against tabular baselines on multi-quarter Kepler FITS."""
    ratios = cfg.get("data", {}).get("split_ratios", {})
    splits = stratified_group_split(
        lc_examples,
        train_ratio=float(ratios.get("train", 0.65)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.20)),
        seed=seed,
    )
    x_tr_cnn = [ex.channels for ex in splits.train]
    x_va_cnn = [ex.channels for ex in splits.val]
    x_te_cnn = [ex.channels for ex in splits.test]
    y_tr = [ex.label for ex in splits.train]
    y_va = [ex.label for ex in splits.val]
    y_te = [ex.label for ex in splits.test]

    cnn_cfg = cfg.get("models", {}).get("pytorch_cnn1d", {})
    eval_cfg = cfg.get("evaluation", {})
    cal_bins = int(eval_cfg.get("calibration_bins", 15))
    n_boot = int(eval_cfg.get("bootstrap_samples", 500))

    c1 = int(cnn_cfg.get("c1", 16))
    c2 = int(cnn_cfg.get("c2", 32))
    kernel_size = int(cnn_cfg.get("kernel_size", 5))
    epochs = int(cnn_cfg.get("epochs", 45))
    batch_size = int(cnn_cfg.get("batch_size", 32))
    l2_reg = float(cnn_cfg.get("l2_reg", 5e-4))
    dropout = float(cnn_cfg.get("dropout", 0.2))
    lr_grid = [float(v) for v in cnn_cfg.get("lr_grid", [0.001, 0.003])]

    best_cnn: tuple[float, OneDCNNModel, dict[str, Any]] | None = None
    for lr in lr_grid:
        cnn = OneDCNNModel(
            c1=c1,
            c2=c2,
            kernel_size=kernel_size,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            l2_reg=l2_reg,
            dropout=dropout,
            seed=seed,
        ).fit(x_tr_cnn, y_tr)
        val_scores = cnn.predict_scores(x_va_cnn)
        _, _, val_ap = precision_recall_curve_and_auc(y_va, val_scores)
        if best_cnn is None or val_ap > best_cnn[0]:
            best_cnn = (
                val_ap,
                cnn,
                {
                    "c1": c1,
                    "c2": c2,
                    "kernel_size": kernel_size,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "l2_reg": l2_reg,
                    "dropout": dropout,
                    "val_pr_auc": round(val_ap, 4),
                },
            )
    assert best_cnn is not None
    cnn_model = best_cnn[1]
    cnn_val_scores = cnn_model.predict_scores(x_va_cnn)
    cnn_test_scores = cnn_model.predict_scores(x_te_cnn)
    cnn_path = artifact_dir / "cnn_1d.json"
    cnn_model.save(cnn_path)
    cnn_loaded = OneDCNNModel.load(cnn_path)
    parity_diffs = {
        "cnn_1d": _max_abs_diff(cnn_test_scores[:50], cnn_loaded.predict_scores(x_te_cnn[:50]))
    }

    cnn_eval, cnn_platt = _evaluate_with_calibration(
        y_val=y_va,
        val_scores=cnn_val_scores,
        y_test=y_te,
        test_scores=cnn_test_scores,
        calibration_bins=cal_bins,
        bootstrap_samples=n_boot,
        seed=seed,
    )
    logger.info(
        "[cnn_1d] val_pr_auc=%.4f test_pr_auc=%.4f roc_auc=%.4f brier=%.4f ece=%.4f",
        best_cnn[2]["val_pr_auc"],
        cnn_eval["pr_auc"],
        cnn_eval["roc_auc"],
        cnn_eval["calibration"]["brier_score"],
        cnn_eval["calibration"]["ece"],
    )

    cohort_models: dict[str, Any] = {
        "cnn_1d": {
            "display_name": "1D Convolutional Neural Network",
            "backend": cnn_model.backend,
            "artifact": cnn_path.name,
            "input_representation": "3-channel phase-folded Kepler PDCSAP_FLUX [global_64, local_64, odd_even_64]",
            "imbalance_strategy": f"Weighted BCEWithLogitsLoss (pos_weight={round((len(y_tr)-sum(y_tr))/max(1,sum(y_tr)), 3)})",
            "selected_hyperparameters": best_cnn[2],
            "validation_pr_auc": best_cnn[2]["val_pr_auc"],
            "loss_history": cnn_model.loss_history,
            "test_metrics": cnn_eval,
        }
    }

    tr_recs = [koi_by_name[ex.kepoi_name] for ex in splits.train if ex.kepoi_name in koi_by_name]
    va_recs = [koi_by_name[ex.kepoi_name] for ex in splits.val if ex.kepoi_name in koi_by_name]
    te_recs = [koi_by_name[ex.kepoi_name] for ex in splits.test if ex.kepoi_name in koi_by_name]

    if len(tr_recs) == len(splits.train) and len(va_recs) == len(splits.val) and len(te_recs) == len(splits.test):
        tf = TabularFeatureTransformer(feature_names=BLS_PHOTOMETRIC_FEATURES).fit(tr_recs)
        lr_c = LogisticRegressionModel(c_reg=1.0, max_iter=600, seed=seed).fit(
            tf.transform(tr_recs, standardize=True), y_tr
        )
        lr_c_thr = select_threshold_on_validation(
            y_va, lr_c.predict_scores(tf.transform(va_recs, standardize=True))
        )
        cohort_models["logistic_regression_cohort"] = {
            "display_name": "Logistic Regression (LC Cohort - 9 BLS features)",
            "backend": lr_c.backend,
            "test_metrics": evaluate_predictions(
                y_true=y_te,
                y_scores=lr_c.predict_scores(tf.transform(te_recs, standardize=True)),
                threshold=lr_c_thr,
                calibration_bins=cal_bins,
            ),
        }

        xgb_c = XGBoostModel(n_estimators=120, max_depth=4, learning_rate=0.05, seed=seed).fit(
            tf.transform(tr_recs, standardize=False), y_tr
        )
        xgb_c_thr = select_threshold_on_validation(
            y_va, xgb_c.predict_scores(tf.transform(va_recs, standardize=False))
        )
        cohort_models["xgboost_cohort"] = {
            "display_name": "XGBoost (LC Cohort - 9 BLS features)",
            "backend": xgb_c.backend,
            "test_metrics": evaluate_predictions(
                y_true=y_te,
                y_scores=xgb_c.predict_scores(tf.transform(te_recs, standardize=False)),
                threshold=xgb_c_thr,
                calibration_bins=cal_bins,
            ),
        }

    return (
        {
            "split_summary": splits.summary(),
            "preprocessing_spec": CANONICAL_CNN_PREPROCESSING_SPEC,
            "sample_views": [
                {
                    "kepoi_name": ex.kepoi_name,
                    "kepid": ex.kepid,
                    "label": ex.label,
                    "source_fits": ex.source_fits,
                    "global_view": ex.channels[0],
                    "local_view": ex.channels[1],
                    "odd_even_diff": ex.channels[2],
                }
                for ex in splits.test[:4]
            ],
            "models": cohort_models,
        },
        cnn_model,
        cnn_eval["threshold"],
        parity_diffs,
        splits,
    )


def _run_tess_cross_mission_evaluation(
    *,
    toi_records: list[Any],
    toi_stats: dict[str, int],
    tess_lc_examples: list[Any],
    bls_trained_models: dict[str, Any],
    cnn_model: OneDCNNModel,
    cnn_threshold: float,
    cal_bins: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Zero-shot evaluate Kepler-trained BLS-feature models & 1D-CNN on independent TESS cohort."""
    y_all = [r.label for r in toi_records]
    feat_dicts_all = [r.to_bls_feature_dict() for r in toi_records]

    tabular_results: dict[str, Any] = {}
    for model_key, (model, transformer, standardize, thr) in bls_trained_models.items():
        x_tess, _ = transformer.transform_feature_dicts(feat_dicts_all, standardize=standardize)
        scores = model.predict_scores(x_tess)
        all_eval = evaluate_predictions(
            y_true=y_all,
            y_scores=scores,
            threshold=thr,
            compute_uncertainty=True,
            calibration_bins=cal_bins,
        )

        # Sensitivity check: confirmed planets only (CP) vs false positives (FP+FA), excluding KP
        cp_fp_idx = [i for i, r in enumerate(toi_records) if r.tfopwg_disp in {"CP", "FP", "FA"}]
        cp_eval = evaluate_predictions(
            y_true=[y_all[i] for i in cp_fp_idx],
            y_scores=[scores[i] for i in cp_fp_idx],
            threshold=thr,
            compute_uncertainty=False,
            calibration_bins=cal_bins,
        )

        tabular_results[model_key] = {
            "display_name": f"Kepler-trained BLS {model_key.replace('_', ' ').title()} on TESS",
            "cp_kp_vs_fp_fa": all_eval,
            "cp_only_vs_fp_fa": cp_eval,
        }
        logger.info(
            "[TESS zero-shot %s] N=%d (CP+KP vs FP+FA) pr_auc=%.4f roc_auc=%.4f brier=%.4f ece=%.4f",
            model_key,
            len(toi_records),
            all_eval["pr_auc"],
            all_eval["roc_auc"],
            all_eval["calibration"]["brier_score"],
            all_eval["calibration"]["ece"],
        )

    cnn_tess_eval: dict[str, Any] | None = None
    if tess_lc_examples:
        x_tess_lc = [ex.channels for ex in tess_lc_examples]
        y_tess_lc = [ex.label for ex in tess_lc_examples]
        tess_cnn_scores = cnn_model.predict_scores(x_tess_lc)
        cnn_tess_eval = {
            "cohort_size": len(tess_lc_examples),
            "positive_count": sum(y_tess_lc),
            "negative_count": len(y_tess_lc) - sum(y_tess_lc),
            "sample_sources": [
                {"toi": ex.kepoi_name, "tic_id": ex.kepid, "label": ex.label, "fits": ex.source_fits}
                for ex in tess_lc_examples[:6]
            ],
            "metrics": evaluate_predictions(
                y_true=y_tess_lc,
                y_scores=tess_cnn_scores,
                threshold=cnn_threshold,
                compute_uncertainty=True,
                calibration_bins=cal_bins,
            ),
        }
        logger.info(
            "[TESS LC zero-shot cnn_1d] N=%d pr_auc=%.4f roc_auc=%.4f",
            len(tess_lc_examples),
            cnn_tess_eval["metrics"]["pr_auc"],
            cnn_tess_eval["metrics"]["roc_auc"],
        )

    return {
        "labeling_policy": TESS_LABELING_POLICY,
        "cohort_stats": toi_stats,
        "feature_set": list(BLS_PHOTOMETRIC_FEATURES),
        "tabular_cross_mission_models": tabular_results,
        "lightcurve_cnn_tess_evaluation": cnn_tess_eval,
    }


def _copy_dir_contents(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run EXO-SCAN reproducible ML experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "ml" / "experiments" / "baseline_config.yaml",
    )
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--max-lc-stars-per-class", type=int, default=None)
    parser.add_argument("--tess-eval-stars-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--no-update-latest", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    if yaml is not None:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    else:
        def _load_simple_yaml(text: str) -> dict[str, Any]:
            lines = text.splitlines()
            root_d: dict[str, Any] = {}
            stack: list[tuple[int, dict[str, Any]]] = [(-1, root_d)]
            for raw in lines:
                line = raw.split("#")[0].rstrip()
                if not line.strip():
                    continue
                indent = len(line) - len(line.lstrip())
                content = line.strip()
                while stack and indent <= stack[-1][0]:
                    stack.pop()
                curr = stack[-1][1]
                if ":" in content:
                    k, v = content.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if not v:
                        new_dict: dict[str, Any] = {}
                        curr[k] = new_dict
                        stack.append((indent, new_dict))
                    else:
                        if v.startswith("[") and v.endswith("]"):
                            items = [x.strip() for x in v[1:-1].split(",") if x.strip()]
                            parsed_items: list[Any] = []
                            for it in items:
                                try:
                                    parsed_items.append(float(it) if "." in it else int(it))
                                except ValueError:
                                    parsed_items.append(it)
                            curr[k] = parsed_items
                        elif v.lower() == "null":
                            curr[k] = None
                        elif v.lower() == "true":
                            curr[k] = True
                        elif v.lower() == "false":
                            curr[k] = False
                        else:
                            try:
                                curr[k] = float(v) if "." in v else int(v)
                            except ValueError:
                                curr[k] = v
            return root_d

        cfg = _load_simple_yaml(config_path.read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    data_cfg = cfg.get("data", {})

    limit_per_class = (
        None
        if (args.limit_per_class == -1)
        else (
            args.limit_per_class
            if args.limit_per_class is not None
            else data_cfg.get("limit_per_class")
        )
    )
    max_lc_stars = int(
        args.max_lc_stars_per_class
        if args.max_lc_stars_per_class is not None
        else data_cfg.get("max_lc_stars_per_class", 75)
    )
    max_quarters = int(data_cfg.get("max_quarters_per_star", 2))
    view_length = int(data_cfg.get("view_length", 64))
    tess_eval_stars = int(
        args.tess_eval_stars_per_class
        if args.tess_eval_stars_per_class is not None
        else data_cfg.get("tess_eval_stars_per_class", 12)
    )
    cal_bins = int(cfg.get("evaluation", {}).get("calibration_bins", 15))

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    immutable_run_id = (
        args.run_id
        if (args.run_id and args.run_id != "latest")
        else f"run_{ts_tag}_s{seed}"
    )

    artifact_dir = _REPO_ROOT / "ml" / "models" / "artifacts" / immutable_run_id
    run_dir = _REPO_ROOT / "ml" / "experiments" / "runs" / immutable_run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("exoscan.train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(run_dir / "training.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

    logger.info("Starting EXO-SCAN experiment run_id=%s seed=%d config=%s", immutable_run_id, seed, config_path)
    (run_dir / "config_snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    env_info = _collect_environment()
    (run_dir / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    ml_data_dir = _REPO_ROOT / "data" / "ml"
    koi_cache = ml_data_dir / "koi_catalog_cohort.json"
    cnn_cache = ml_data_dir / "kepler_lc_cnn_cohort.json"
    toi_cache = ml_data_dir / "tess_toi_catalog.json"
    tess_lc_cache = ml_data_dir / "tess_lc_cnn_cohort.json"

    logger.info("Fetching/loading Kepler KOI catalog (limit_per_class=%s)...", limit_per_class)
    records = fetch_nasa_koi_catalog(
        limit_per_class=limit_per_class,
        cache_path=koi_cache,
        force_refresh=args.refresh_data,
    )
    logger.info(
        "Loaded %d KOIs (%d CONFIRMED, %d FALSE POSITIVE, %d unique KICs)",
        len(records),
        sum(r.label == 1 for r in records),
        sum(r.label == 0 for r in records),
        len({r.kepid for r in records}),
    )

    split_ratios = data_cfg.get("split_ratios", {})
    tabular_splits = stratified_group_split(
        records,
        train_ratio=float(split_ratios.get("train", 0.65)),
        val_ratio=float(split_ratios.get("val", 0.15)),
        test_ratio=float(split_ratios.get("test", 0.20)),
        seed=seed,
    )

    if args.dry_run:
        logger.info("Dry-run split summary: %s", json.dumps(tabular_splits.summary()))
        return 0

    logger.info("Building/loading Kepler multi-quarter FITS CNN cohort (max_stars_per_class=%d, max_quarters=%d)...", max_lc_stars, max_quarters)
    lc_examples = build_real_lightcurve_cnn_cohort(
        records,
        max_stars_per_class=max_lc_stars,
        max_quarters_per_star=max_quarters,
        view_length=view_length,
        cache_path=cnn_cache,
        force_refresh=args.refresh_data,
    )
    logger.info("Kepler LC CNN cohort ready: %d KOI examples across %d unique KICs", len(lc_examples), len({e.kepid for e in lc_examples}))

    logger.info("Fetching/loading independent NASA TESS TOI evaluation catalog...")
    toi_records, toi_stats = fetch_nasa_tess_toi_cohort(
        kepler_records=records,
        cache_path=toi_cache,
        force_refresh=args.refresh_data,
    )
    logger.info("TESS TOI clean cohort stats: %s", json.dumps(toi_stats))

    logger.info("Building/loading independent TESS FITS light-curve evaluation cohort (max_stars_per_class=%d)...", tess_eval_stars)
    tess_lc_examples = build_real_tess_lightcurve_cohort(
        toi_records,
        max_stars_per_class=tess_eval_stars,
        view_length=view_length,
        cache_path=tess_lc_cache,
        force_refresh=args.refresh_data,
    )
    logger.info("TESS LC evaluation cohort ready: %d TOIs", len(tess_lc_examples))

    dataset_manifest = {
        "kepler_koi_catalog": {
            "path": str(koi_cache),
            "sha256": _sha256_file(koi_cache) if koi_cache.exists() else None,
            "total_records": len(records),
            "unique_stars": len({r.kepid for r in records}),
            "confirmed": sum(r.label == 1 for r in records),
            "false_positive": sum(r.label == 0 for r in records),
        },
        "kepler_lightcurve_cnn_cohort": {
            "path": str(cnn_cache),
            "sha256": _sha256_file(cnn_cache) if cnn_cache.exists() else None,
            "total_examples": len(lc_examples),
            "unique_stars": len({e.kepid for e in lc_examples}),
            "confirmed": sum(e.label == 1 for e in lc_examples),
            "false_positive": sum(e.label == 0 for e in lc_examples),
        },
        "tess_toi_catalog": {
            "path": str(toi_cache),
            "sha256": _sha256_file(toi_cache) if toi_cache.exists() else None,
            **toi_stats,
        },
        "tess_lightcurve_cohort": {
            "path": str(tess_lc_cache),
            "sha256": _sha256_file(tess_lc_cache) if tess_lc_cache.exists() else None,
            "total_examples": len(tess_lc_examples),
        },
    }
    (run_dir / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")

    # Track A1: Full 11 physical KOI features
    tabular_exp, _, parity_a1 = _run_tabular_suite(
        tabular_splits,
        feature_names=TABULAR_PHYSICAL_FEATURES,
        transformer_filename="tabular_transformer.json",
        prefix="",
        artifact_dir=artifact_dir,
        cfg=cfg,
        seed=seed,
        logger=logger,
    )

    # Track A2: 9 Cross-Mission / Blind-BLS Parity Features
    bls_exp, bls_models, parity_a2 = _run_tabular_suite(
        tabular_splits,
        feature_names=BLS_PHOTOMETRIC_FEATURES,
        transformer_filename="bls_transformer.json",
        prefix="bls_",
        artifact_dir=artifact_dir,
        cfg=cfg,
        seed=seed,
        logger=logger,
    )

    # Track B: Upgraded PyTorch 1D-CNN on Multi-Quarter Kepler MAST FITS
    koi_by_name = {r.kepoi_name: r for r in records}
    cnn_exp, cnn_model, cnn_thr, parity_b, cnn_splits = _run_lightcurve_cohort_experiment(
        lc_examples,
        koi_by_name,
        artifact_dir=artifact_dir,
        cfg=cfg,
        seed=seed,
        logger=logger,
    )

    # Track C: Independent Cross-Mission TESS Generalization
    tess_exp = _run_tess_cross_mission_evaluation(
        toi_records=toi_records,
        toi_stats=toi_stats,
        tess_lc_examples=tess_lc_examples,
        bls_trained_models=bls_models,
        cnn_model=cnn_model,
        cnn_threshold=cnn_thr,
        cal_bins=cal_bins,
        logger=logger,
    )

    # Record exact star & KOI split assignments
    splits_payload = {
        "tabular_track": {
            "train_kepids": sorted(tabular_splits.train_stars),
            "val_kepids": sorted(tabular_splits.val_stars),
            "test_kepids": sorted(tabular_splits.test_stars),
            "train_kepois": [r.kepoi_name for r in tabular_splits.train],
            "val_kepois": [r.kepoi_name for r in tabular_splits.val],
            "test_kepois": [r.kepoi_name for r in tabular_splits.test],
        },
        "lightcurve_cnn_track": {
            "train_kepids": sorted(cnn_splits.train_stars),
            "val_kepids": sorted(cnn_splits.val_stars),
            "test_kepids": sorted(cnn_splits.test_stars),
            "train_kepois": [ex.kepoi_name for ex in cnn_splits.train],
            "val_kepois": [ex.kepoi_name for ex in cnn_splits.val],
            "test_kepois": [ex.kepoi_name for ex in cnn_splits.test],
        },
    }
    (run_dir / "splits.json").write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")

    # Serialization parity & SHA-256 artifact hashes
    save_load_parity = {**parity_a1, **parity_a2, **parity_b}
    for name, diff in save_load_parity.items():
        if diff > 1e-5:
            raise RuntimeError(f"Save/load prediction parity check failed for {name}: max_abs_diff={diff}")
    artifact_hashes = {
        p.name: _sha256_file(p) for p in sorted(artifact_dir.iterdir()) if p.is_file()
    }
    (run_dir / "artifact_hashes.json").write_text(
        json.dumps({"sha256": artifact_hashes, "save_load_max_abs_diff": save_load_parity}, indent=2),
        encoding="utf-8",
    )

    report = {
        "schema_version": "2.0",
        "run_id": immutable_run_id,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "reproduce_command": (
            f"PYTHONPATH=exo-scan/backend:exo-scan exo-scan/.venv/bin/python "
            f"-m ml.experiments.run_experiment --config exo-scan/ml/experiments/baseline_config.yaml "
            f"--seed {seed}"
        ),
        "environment": env_info,
        "config_snapshot": cfg,
        "labeling_policy": LABELING_POLICY,
        "dataset_manifest": dataset_manifest,
        "tabular_catalog_track": tabular_exp,
        "bls_photometric_track": bls_exp,
        "lightcurve_cnn_track": cnn_exp,
        "cross_mission_tess_track": tess_exp,
        "save_load_parity": save_load_parity,
        "artifact_hashes": artifact_hashes,
        "artifact_directory": str(artifact_dir),
    }

    report_path = run_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.no_update_latest:
        latest_artifacts = _REPO_ROOT / "ml" / "models" / "artifacts" / "latest"
        latest_runs = _REPO_ROOT / "ml" / "experiments" / "runs" / "latest"
        _copy_dir_contents(artifact_dir, latest_artifacts)
        _copy_dir_contents(run_dir, latest_runs)
        logger.info("Mirrored verified artifacts and run report to 'latest' symlinks/directories.")

    logger.info("Completed experiment run %s. Report saved to %s", immutable_run_id, report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
