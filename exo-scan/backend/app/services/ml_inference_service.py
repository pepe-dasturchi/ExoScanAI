"""Service layer for ML model registry, live inference on saved artifacts, and experiment reports."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from app.acquisition import CadenceType, MissionType, NasaDataAcquisitionService
from app.acquisition.nasa_clients import validate_identifier
from app.config import get_settings
from app.core.cache import get_api_cache
from app.core.errors import ApiDomainError
from app.core.logging import get_logger
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig
from app.services.target_service import fetch_kois_for_target

logger = get_logger("services.ml")

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_KEPOI_RE = re.compile(r"^K\d{5}\.\d{2}$")

CALIBRATION_DISCLAIMER = (
    "Model outputs are uncalibrated ranking scores conditioned on the labeled KOI cohort "
    "(CONFIRMED vs FALSE POSITIVE). They do not represent calibrated Bayesian posterior "
    "probabilities of planet existence."
)


def _ensure_ml_importable() -> Path:
    repo_root = get_settings().repo_root
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return repo_root


def _validate_run_id(run_id: str) -> str:
    cleaned = run_id.strip()
    if not _RUN_ID_RE.match(cleaned):
        raise ApiDomainError(400, "INVALID_RUN_ID", "run_id must be 1-32 alphanumeric/dash/underscore characters.")
    return cleaned


def _confine_path(base_dir: Path, *parts: str) -> Path:
    base_resolved = base_dir.resolve()
    target = base_resolved.joinpath(*parts).resolve()
    if not target.is_relative_to(base_resolved):
        raise ApiDomainError(400, "INVALID_PATH", "Resolved path escapes allowed directory.")
    return target


def _load_report(run_id: str) -> dict[str, Any] | None:
    repo_root = _ensure_ml_importable()
    runs_base = repo_root / "ml" / "experiments" / "runs"
    report_path = _confine_path(runs_base, run_id, "evaluation_report.json")
    if not report_path.exists():
        return None
    cache = get_api_cache()
    mtime = report_path.stat().st_mtime
    cache_key = f"ml_report:{run_id}:{mtime}"
    cached = cache.get(cache_key)
    if cached is not None:
        return dict(cached)
    data = json.loads(report_path.read_text(encoding="utf-8"))
    cache.set(cache_key, data, ttl_sec=300.0)
    return data


def list_experiments(run_id: str | None = None) -> dict[str, Any]:
    """List available ML experiment runs and return full evaluation report for the selected run."""
    repo_root = _ensure_ml_importable()
    runs_base = (repo_root / "ml" / "experiments" / "runs").resolve()
    available_runs: list[str] = []
    if runs_base.exists():
        for entry in sorted(runs_base.iterdir()):
            if entry.is_dir() and (entry / "evaluation_report.json").is_file():
                available_runs.append(entry.name)

    selected = _validate_run_id(run_id) if run_id else ("latest" if "latest" in available_runs else (available_runs[0] if available_runs else "latest"))
    report = _load_report(selected)
    if report is None:
        raise ApiDomainError(
            status_code=404,
            code="EXPERIMENT_NOT_FOUND",
            message=f"No evaluation report found for run_id={selected!r}. Run scripts/train_ml.sh first.",
        )

    return {
        "available_runs": available_runs,
        "selected_run_id": selected,
        "report": report,
    }


def list_models(run_id: str = "latest") -> dict[str, Any]:
    """Discover trained model artifacts on disk and join with Validation/Test metrics."""
    clean_run_id = _validate_run_id(run_id)
    repo_root = _ensure_ml_importable()
    artifacts_base = repo_root / "ml" / "models" / "artifacts"
    run_artifact_dir = _confine_path(artifacts_base, clean_run_id)
    report = _load_report(clean_run_id) or {}

    tabular_models = report.get("tabular_catalog_track", {}).get("models", {})
    lc_models = report.get("lightcurve_cnn_track", {}).get("models", {})

    specs = [
        ("logistic_regression", "Logistic Regression (Baseline)", tabular_models.get("logistic_regression", {})),
        ("random_forest", "Random Forest", tabular_models.get("random_forest", {})),
        ("xgboost", "XGBoost", tabular_models.get("xgboost", {})),
        ("cnn_1d", "1D Convolutional Neural Network", lc_models.get("cnn_1d", {})),
    ]

    models_out: list[dict[str, Any]] = []
    for model_name, default_display, meta in specs:
        art_path = _confine_path(artifacts_base, clean_run_id, f"{model_name}.json")
        if not art_path.is_file():
            continue
        artifact_header = json.loads(art_path.read_text(encoding="utf-8"))
        test_metrics = meta.get("test_metrics", {})
        models_out.append(
            {
                "model_name": model_name,
                "display_name": meta.get("display_name", default_display),
                "run_id": clean_run_id,
                "backend": artifact_header.get("backend", meta.get("backend", "unknown")),
                "artifact_path": str(art_path.relative_to(repo_root)),
                "artifact_size_bytes": art_path.stat().st_size,
                "ready_for_inference": True,
                "input_representation": meta.get("input_representation"),
                "selected_hyperparameters": meta.get("selected_hyperparameters", {}),
                "validation_pr_auc": meta.get("validation_pr_auc"),
                "operating_threshold": test_metrics.get("threshold", 0.5),
                "test_metrics_summary": {
                    k: test_metrics.get(k)
                    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "confusion_matrix")
                    if k in test_metrics
                },
            }
        )

    if not models_out and not run_artifact_dir.exists():
        raise ApiDomainError(
            status_code=404,
            code="MODELS_NOT_TRAINED",
            message=f"No trained model artifacts found in run_id={clean_run_id!r}. Run scripts/train_ml.sh first.",
        )

    return {
        "run_id": clean_run_id,
        "count": len(models_out),
        "calibration_disclaimer": CALIBRATION_DISCLAIMER,
        "models": models_out,
    }


def _get_train_tabular_transformer(
    clean_run_id: str,
    seed: int,
    *,
    filename: str = "tabular_transformer.json",
) -> tuple[Any, bool]:
    """Load persisted Train-only TabularFeatureTransformer or reconstruct deterministically."""
    repo_root = _ensure_ml_importable()
    cache = get_api_cache()
    artifacts_base = repo_root / "ml" / "models" / "artifacts"
    tf_path = _confine_path(artifacts_base, clean_run_id, filename)

    from ml.data.labeling import BLS_PHOTOMETRIC_FEATURES, TABULAR_PHYSICAL_FEATURES
    from ml.models.tabular_preprocess import TabularFeatureTransformer

    if tf_path.is_file():
        mtime = tf_path.stat().st_mtime
        cache_key = f"ml_tabular_transformer:{clean_run_id}:{filename}:{mtime}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached, True
        transformer = TabularFeatureTransformer.load(tf_path)
        cache.set(cache_key, transformer, ttl_sec=1800.0)
        return transformer, True

    cache_key = f"ml_tabular_transformer:fallback:{filename}:{seed}"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached, False

    from ml.data.nasa_koi_cohort import fetch_nasa_koi_catalog
    from ml.data.splitting import stratified_group_split

    koi_cache = get_settings().data_dir / "ml" / "koi_catalog_cohort.json"
    records = fetch_nasa_koi_catalog(limit_per_class=None, cache_path=koi_cache)
    splits = stratified_group_split(records, seed=seed)
    feat_names = BLS_PHOTOMETRIC_FEATURES if filename.startswith("bls_") else TABULAR_PHYSICAL_FEATURES
    transformer = TabularFeatureTransformer(feature_names=feat_names).fit(splits.train)
    cache.set(cache_key, transformer, ttl_sec=1800.0)
    return transformer, False


def _load_cached_model(
    model_name: str,
    clean_run_id: str,
    art_path: Path,
    *,
    cache_variant: str = "catalog",
) -> Any:
    _ensure_ml_importable()
    cache = get_api_cache()
    mtime = art_path.stat().st_mtime
    cache_key = f"ml_model:{clean_run_id}:{cache_variant}:{model_name}:{mtime}"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    if model_name == "cnn_1d":
        from ml.models.cnn_1d import OneDCNNModel

        model = OneDCNNModel.load(art_path)
    elif model_name == "logistic_regression":
        from ml.models.logistic_regression import LogisticRegressionModel

        model = LogisticRegressionModel.load(art_path)
    elif model_name == "random_forest":
        from ml.models.random_forest import RandomForestModel

        model = RandomForestModel.load(art_path)
    elif model_name == "xgboost":
        from ml.models.xgboost_model import XGBoostModel

        model = XGBoostModel.load(art_path)
    else:
        raise ApiDomainError(400, "INVALID_MODEL_NAME", f"Unsupported model_name {model_name!r}.")

    cache.set(cache_key, model, ttl_sec=1800.0)
    return model


def _load_platt_calibrator(
    artifacts_base: Path, clean_run_id: str, filename: str, model_name: str
) -> tuple[float, float] | None:
    platt_path = _confine_path(artifacts_base, clean_run_id, filename)
    if not platt_path.is_file():
        return None
    try:
        payload = json.loads(platt_path.read_text(encoding="utf-8"))
        entry = payload.get(model_name)
        if isinstance(entry, dict) and "coef" in entry and "intercept" in entry:
            return float(entry["coef"]), float(entry["intercept"])
    except Exception:
        return None
    return None


def warmup_models(run_id: str = "latest") -> list[str]:
    """Preload trained ML artifacts and transformer into process cache on startup."""
    clean_run_id = _validate_run_id(run_id)
    repo_root = _ensure_ml_importable()
    artifacts_base = repo_root / "ml" / "models" / "artifacts"
    warmed: list[str] = []

    report = _load_report(clean_run_id) or {}
    seed = int(report.get("seed", 42))
    for tf_name in ("tabular_transformer.json", "bls_transformer.json"):
        try:
            _get_train_tabular_transformer(clean_run_id, seed, filename=tf_name)
        except Exception as exc:
            logger.debug("Optional transformer warmup skipped for %s: %s", tf_name, exc)

    for model_name in ("logistic_regression", "random_forest", "xgboost", "cnn_1d"):
        art_path = _confine_path(artifacts_base, clean_run_id, f"{model_name}.json")
        if art_path.is_file():
            try:
                _load_cached_model(model_name, clean_run_id, art_path, cache_variant="tabular_catalog_track")
                warmed.append(model_name)
            except Exception as exc:
                logger.warning("Failed to preload model artifact %s: %s", model_name, exc)
        if model_name != "cnn_1d":
            bls_path = _confine_path(artifacts_base, clean_run_id, f"bls_{model_name}.json")
            if bls_path.is_file():
                try:
                    _load_cached_model(model_name, clean_run_id, bls_path, cache_variant="bls_photometric")
                except Exception as exc:
                    logger.warning("Failed to preload BLS model artifact %s: %s", model_name, exc)
    return warmed


def predict_transit(
    *,
    model_name: str,
    run_id: str = "latest",
    target_id: str | None = None,
    kepoi_name: str | None = None,
    features: dict[str, float | None] | None = None,
    lightcurve_channels: list[list[float]] | None = None,
    feature_track: str = "auto",
    mission_hint: str | None = None,
) -> dict[str, Any]:
    """Run real inference using a saved trained EXO-SCAN model artifact."""
    if model_name not in {"logistic_regression", "random_forest", "xgboost", "cnn_1d"}:
        raise ApiDomainError(400, "INVALID_MODEL_NAME", f"Unsupported model_name {model_name!r}.")
    clean_run_id = _validate_run_id(run_id)
    repo_root = _ensure_ml_importable()

    artifacts_base = repo_root / "ml" / "models" / "artifacts"
    report = _load_report(clean_run_id) or {}
    seed = int(report.get("seed", 42))

    koi_entry: dict[str, Any] | None = None
    clean_target = validate_identifier(target_id) if target_id else None
    clean_kepoi = kepoi_name.strip().upper() if kepoi_name else None
    if clean_kepoi and not _KEPOI_RE.match(clean_kepoi):
        raise ApiDomainError(400, "INVALID_KEPOI", "kepoi_name must follow NASA format e.g. 'K00072.01'.")

    if clean_kepoi or clean_target:
        kic_lookup: int | None = None
        if clean_target and not clean_kepoi:
            target_res = NasaDataAcquisitionService().search_target(clean_target)
            kic_lookup = target_res.kic_id
            clean_target = target_res.canonical_name
            if mission_hint is None and target_res.tic_id is not None and target_res.kic_id is None:
                mission_hint = "TESS"
        if kic_lookup is not None or clean_kepoi is not None:
            kois = fetch_kois_for_target(kic_id=kic_lookup, kepoi_name=clean_kepoi)
            if kois:
                koi_entry = kois[0]
                clean_kepoi = clean_kepoi or koi_entry["kepoi_name"]

    from ml.data.labeling import BLS_PHOTOMETRIC_FEATURES, TABULAR_PHYSICAL_FEATURES
    from ml.evaluation.metrics import apply_platt_calibrator

    imputed_features: list[str] = []
    ensemble_stats: dict[str, Any] | None = None
    preprocessing_parity_verified = True
    model_meta: dict[str, Any] = {}
    platt_recalibrated_score: float | None = None
    active_track_label = "lightcurve_cnn_track"

    if model_name == "cnn_1d":
        from ml.preprocessing.cnn_representations import (
            CANONICAL_CNN_PREPROCESSING_SPEC,
            build_cnn_lightcurve_views,
            validate_cnn_channels,
        )

        art_path = _confine_path(artifacts_base, clean_run_id, "cnn_1d.json")
        if not art_path.is_file():
            raise ApiDomainError(
                status_code=404,
                code="MODEL_ARTIFACT_NOT_FOUND",
                message=f"Saved artifact for model={model_name!r} (run_id={clean_run_id!r}) was not found.",
            )
        model = _load_cached_model("cnn_1d", clean_run_id, art_path, cache_variant="cnn")
        model_meta = (
            report.get("lightcurve_cnn_track", {})
            .get("models", {})
            .get("cnn_1d", {})
        )
        threshold = float(model_meta.get("test_metrics", {}).get("threshold", 0.5))
        expected_view_len = int(CANONICAL_CNN_PREPROCESSING_SPEC["view_length"])

        if lightcurve_channels is not None:
            try:
                channels = validate_cnn_channels(
                    lightcurve_channels, expected_channels=3, expected_length=expected_view_len
                )
            except ValueError as exc:
                raise ApiDomainError(422, "INVALID_CNN_INPUT", str(exc)) from exc
            input_source = "user_supplied_lightcurve_channels"
        else:
            lookup_id = clean_target or (f"KIC {koi_entry['kepid']}" if koi_entry else None)
            if not lookup_id:
                raise ApiDomainError(
                    400,
                    "CNN_INPUT_REQUIRED",
                    "1D-CNN inference requires lightcurve_channels or a valid Kepler/TESS target_id/kepoi_name.",
                )
            acq = NasaDataAcquisitionService()
            use_mission = MissionType.TESS if (mission_hint == "TESS") else MissionType.KEPLER
            use_cadence = CadenceType.ANY if use_mission == MissionType.TESS else CadenceType.LONG
            _, downloads = acq.download_observations(
                lookup_id, mission=use_mission, cadence=use_cadence, max_files=1
            )
            if not downloads:
                raise ApiDomainError(404, "OBSERVATION_UNAVAILABLE", f"No FITS available for {lookup_id}.")
            period = (koi_entry or {}).get("koi_period")
            epoch = (koi_entry or {}).get("koi_time0bk")
            dur = (koi_entry or {}).get("koi_duration")
            prep = PhotometricPreprocessor().run_on_fits(
                Path(downloads[0].local_fits_path),
                config=PreprocessingConfig(
                    flux_channel=CANONICAL_CNN_PREPROCESSING_SPEC["flux_channel"],
                    quality_mask_mode=CANONICAL_CNN_PREPROCESSING_SPEC["quality_mask_mode"],
                    normalization_mode=CANONICAL_CNN_PREPROCESSING_SPEC["normalization_mode"],
                    sigma_upper=float(CANONICAL_CNN_PREPROCESSING_SPEC["sigma_upper"]),
                    sigma_lower=float(CANONICAL_CNN_PREPROCESSING_SPEC["sigma_lower"]),
                    protect_coherent_dips=bool(CANONICAL_CNN_PREPROCESSING_SPEC["protect_coherent_dips"]),
                    detrend_method=CANONICAL_CNN_PREPROCESSING_SPEC["detrend_method"],
                    detrend_window_cadences=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_window_cadences"]),
                    detrend_window_hours=float(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_window_hours"]),
                    detrend_polyorder=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_polyorder"]),
                    detrend_iterations=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_iterations"]),
                    period_days=period,
                    epoch_bjd=epoch,
                    transit_duration_hours=dur,
                    run_bls_search=period is None,
                ),
                save_outputs=False,
            )
            ti = prep.transit_inspection
            if ti is None:
                raise ApiDomainError(
                    422,
                    "INSUFFICIENT_EPHEMERIS",
                    "Unable to determine period/epoch to phase-fold 1D-CNN views.",
                )
            channels = build_cnn_lightcurve_views(
                time=prep.processed_time,
                detrended_flux=prep.processed_flux,
                period_days=ti.period_days,
                epoch_bkjd=ti.epoch_bjd,
                duration_hours=ti.duration_hours,
                view_length=expected_view_len,
            )
            input_source = f"preprocessed_mast_fits:{downloads[0].filename}"

        score = float(model.predict_scores([channels])[0])
        features_used: dict[str, float | None] = {
            "channel_length": float(len(channels[0])),
            "period_days": (koi_entry or {}).get("koi_period"),
            "duration_hours": (koi_entry or {}).get("koi_duration"),
        }
        feature_completeness = 1.0
    else:
        bls_art_path = _confine_path(artifacts_base, clean_run_id, f"bls_{model_name}.json")
        bls_tf_path = _confine_path(artifacts_base, clean_run_id, "bls_transformer.json")
        wants_bls_track = (
            feature_track == "bls_photometric"
            or (
                feature_track == "auto"
                and features is not None
                and koi_entry is None
                and not any(k in features for k in ("koi_impact", "koi_model_snr", "koi_kepmag"))
            )
        )
        use_bls_track = wants_bls_track and bls_art_path.is_file() and bls_tf_path.is_file()

        if use_bls_track:
            feature_schema = BLS_PHOTOMETRIC_FEATURES
            art_path = bls_art_path
            tf_filename = "bls_transformer.json"
            platt_filename = "bls_platt_calibrators.json"
            active_track_label = "bls_photometric_track"
        else:
            feature_schema = TABULAR_PHYSICAL_FEATURES
            art_path = _confine_path(artifacts_base, clean_run_id, f"{model_name}.json")
            tf_filename = "tabular_transformer.json"
            platt_filename = "platt_calibrators.json"
            active_track_label = "tabular_catalog_track"

        if not art_path.is_file():
            raise ApiDomainError(
                status_code=404,
                code="MODEL_ARTIFACT_NOT_FOUND",
                message=f"Saved artifact for model={model_name!r} (run_id={clean_run_id!r}) was not found.",
            )

        merged_features: dict[str, float | None] = {}
        for feat in feature_schema:
            val = None
            if features and feat in features:
                val = features[feat]
            elif koi_entry and feat in koi_entry:
                val = koi_entry[feat]
            elif feat == "duty_cycle":
                per = features.get("koi_period") if features else (koi_entry or {}).get("koi_period")
                dur = features.get("koi_duration") if features else (koi_entry or {}).get("koi_duration")
                if per and dur and float(per) > 0 and float(dur) > 0:
                    val = (float(dur) / 24.0) / float(per)
            if val is not None:
                try:
                    fval = float(val)
                    merged_features[feat] = fval if math.isfinite(fval) else None
                except (TypeError, ValueError):
                    merged_features[feat] = None
            else:
                merged_features[feat] = None

        if all(v is None for v in merged_features.values()):
            raise ApiDomainError(
                status_code=404,
                code="TARGET_FEATURES_UNAVAILABLE",
                message="Could not resolve physical observables for this target; provide physical features explicitly.",
            )

        transformer, parity_from_artifact = _get_train_tabular_transformer(
            clean_run_id, seed, filename=tf_filename
        )
        preprocessing_parity_verified = parity_from_artifact
        model_meta = (
            report.get(active_track_label, {})
            .get("models", {})
            .get(model_name, {})
        )
        threshold = float(model_meta.get("test_metrics", {}).get("threshold", 0.5))

        standardize = model_name == "logistic_regression"
        vec, imputed_batch = transformer.transform_feature_dicts(
            [merged_features], standardize=standardize
        )
        imputed_features = imputed_batch[0]

        model = _load_cached_model(
            model_name, clean_run_id, art_path, cache_variant=active_track_label
        )
        if model_name == "random_forest":
            ensemble_stats = model.predict_scores_with_uncertainty(vec, threshold=threshold)[0]
            score = float(ensemble_stats["score"])
        else:
            score = float(model.predict_scores(vec)[0])

        platt_params = _load_platt_calibrator(artifacts_base, clean_run_id, platt_filename, model_name)
        if platt_params is not None:
            platt_recalibrated_score = round(
                float(apply_platt_calibrator([score], platt_params[0], platt_params[1])[0]), 6
            )

        features_used = merged_features
        feature_completeness = round(
            1.0 - (len(imputed_features) / max(1, len(feature_schema))), 4
        )
        if use_bls_track:
            input_source = "bls_photometric_9feat_parity"
        elif features and not koi_entry:
            input_source = "user_supplied_features"
        elif features and koi_entry:
            input_source = "nasa_koi_cumulative_plus_overrides"
        else:
            input_source = "nasa_exoplanet_archive_koi_cumulative"

    score = max(0.0, min(1.0, score))
    pred_class = 1 if score >= threshold else 0
    pred_label = "CONFIRMED_LIKE_SIGNAL" if pred_class == 1 else "FALSE_POSITIVE_LIKE"

    p_clamped = min(1.0 - 1e-6, max(1e-6, score))
    entropy_bits = -(
        p_clamped * math.log2(p_clamped) + (1.0 - p_clamped) * math.log2(1.0 - p_clamped)
    )
    margin = abs(score - threshold)
    if margin >= 0.25 and (ensemble_stats is None or ensemble_stats["ensemble_agreement"] >= 0.75):
        confidence_tier = "high"
    elif margin >= 0.10:
        confidence_tier = "moderate"
    else:
        confidence_tier = "low"

    test_metrics = model_meta.get("test_metrics", {})
    calibration_block = test_metrics.get("calibration", {})
    pr_auc_ci = test_metrics.get("uncertainty_ci95", {}).get("pr_auc")
    model_test_calibration: dict[str, Any] = {}
    if calibration_block:
        model_test_calibration.update(calibration_block)
    if isinstance(pr_auc_ci, dict):
        model_test_calibration["test_pr_auc_ci95"] = [
            pr_auc_ci.get("ci95_low"),
            pr_auc_ci.get("ci95_high"),
        ]

    notes: list[str] = []
    if confidence_tier == "low":
        notes.append(
            f"Borderline ranking score ({score:.3f}) lies within {margin:.3f} of operating threshold ({threshold:.3f})."
        )
    if imputed_features:
        notes.append(
            f"{len(imputed_features)} missing observable(s) imputed using training-split medians: {', '.join(imputed_features)}."
        )
    if ensemble_stats is not None:
        notes.append(
            f"Random Forest tree agreement: {ensemble_stats['ensemble_agreement'] * 100:.1f}% across {ensemble_stats['n_estimators']} trees (std={ensemble_stats['ensemble_std']:.3f})."
        )
    if platt_recalibrated_score is not None:
        notes.append(
            f"Validation-fit Platt recalibrated score estimate: {platt_recalibrated_score:.4f} (Kepler KOI cohort prior)."
        )
    if mission_hint and mission_hint.upper() in {"TESS", "K2"}:
        notes.append(
            f"Cross-mission domain shift ({mission_hint.upper()}): models were trained on Kepler long-cadence data; "
            "independent zero-shot TESS benchmark PR-AUC is ~0.718 (vs ~0.936 on Kepler). Treat score as exploratory triage only."
        )
    notes.append("Score is an uncalibrated transit-candidate ranking index, not a confirmed-planet posterior probability.")

    uncertainty = {
        "decision_margin": round(margin, 6),
        "binary_entropy_bits": round(entropy_bits, 6),
        "confidence_tier": confidence_tier,
        "imputed_feature_count": len(imputed_features),
        "imputed_features": imputed_features,
        "feature_completeness": feature_completeness,
        "ensemble_score_std": ensemble_stats["ensemble_std"] if ensemble_stats else None,
        "ensemble_ci95": ensemble_stats["ensemble_ci95"] if ensemble_stats else None,
        "ensemble_agreement": ensemble_stats["ensemble_agreement"] if ensemble_stats else None,
        "n_estimators": ensemble_stats["n_estimators"] if ensemble_stats else None,
        "platt_recalibrated_score": platt_recalibrated_score,
        "preprocessing_parity_verified": preprocessing_parity_verified,
        "model_test_calibration": model_test_calibration,
        "notes": notes,
    }

    logger.info(
        "Executed ML inference",
        extra={
            "structured": {
                "model_name": model_name,
                "track": active_track_label,
                "run_id": clean_run_id,
                "target": clean_target or clean_kepoi,
                "score": round(score, 6),
                "predicted_class": pred_class,
                "confidence_tier": confidence_tier,
            }
        },
    )

    return {
        "model_name": model_name,
        "run_id": clean_run_id,
        "backend": model.backend,
        "target_identifier": clean_target,
        "kepoi_name": clean_kepoi,
        "ranking_score": round(score, 6),
        "operating_threshold": round(threshold, 6),
        "predicted_label": pred_label,
        "predicted_class": pred_class,
        "is_calibrated_probability": False,
        "calibration_disclaimer": CALIBRATION_DISCLAIMER,
        "input_source": input_source,
        "features_used": features_used,
        "artifact_path": str(art_path.relative_to(repo_root)),
        "uncertainty": uncertainty,
    }
