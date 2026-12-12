"""Service layer connecting NASA FITS acquisition, 9-stage preprocessing, BLS detection, and ML classification."""

from __future__ import annotations

import inspect
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.acquisition import CadenceType, MissionType, NasaDataAcquisitionService
from app.acquisition.exceptions import ObservationUnavailableError
from app.acquisition.nasa_clients import validate_identifier
from app.config import get_settings
from app.core.errors import ApiDomainError
from app.core.jobs import AnalysisJob, get_job_manager
from app.core.logging import get_logger
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig
from app.services.ml_inference_service import predict_transit
from app.services.target_service import fetch_kois_for_target

logger = get_logger("services.detection")


def _ensure_ml_importable() -> None:
    repo_root = str(get_settings().repo_root)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _emit_stage(
    stage_cb: Callable[..., None] | None,
    stage: str,
    percent: int,
    detail: str,
) -> None:
    if stage_cb is None:
        return
    try:
        sig = inspect.signature(stage_cb)
        if len(sig.parameters) >= 3:
            stage_cb(stage, percent, detail)
            return
    except (TypeError, ValueError):
        pass
    stage_cb(stage)


def _matches_canonical_cnn_config(cfg: PreprocessingConfig, spec: dict[str, Any]) -> bool:
    return (
        cfg.flux_channel == spec["flux_channel"]
        and cfg.quality_mask_mode == spec["quality_mask_mode"]
        and cfg.normalization_mode == spec["normalization_mode"]
        and abs(cfg.sigma_upper - float(spec["sigma_upper"])) < 1e-6
        and cfg.sigma_lower is not None
        and abs(cfg.sigma_lower - float(spec["sigma_lower"])) < 1e-6
        and cfg.protect_coherent_dips == bool(spec["protect_coherent_dips"])
        and cfg.detrend_method == spec["detrend_method"]
        and cfg.detrend_window_cadences == int(spec["detrend_window_cadences"])
        and cfg.detrend_polyorder == int(spec["detrend_polyorder"])
        and cfg.detrend_iterations == int(spec["detrend_iterations"])
    )


def _build_extracted_signal_features(
    *,
    transit_inspection: Any,
    target_res: Any,
    koi_entry: dict[str, Any] | None,
) -> dict[str, float | None]:
    """Assemble physical ML feature vector directly from BLS/photometric measurements + stellar metadata."""
    period = float(transit_inspection.period_days)
    duration = float(transit_inspection.duration_hours)
    depth_ppm = max(0.0, float(transit_inspection.depth_ppm))
    snr = float(transit_inspection.snr)
    ror = round(math.sqrt(depth_ppm / 1e6), 6) if depth_ppm > 0 else None
    duty_cycle = round((duration / 24.0) / period, 6) if period > 0 and duration > 0 else None

    teff = (
        float(target_res.stellar_teff_k)
        if target_res.stellar_teff_k is not None
        else (koi_entry or {}).get("koi_steff")
    )
    srad = (
        float(target_res.stellar_radius_solar)
        if target_res.stellar_radius_solar is not None
        else (koi_entry or {}).get("koi_srad")
    )
    slogg = (
        float(target_res.stellar_logg)
        if getattr(target_res, "stellar_logg", None) is not None
        else (koi_entry or {}).get("koi_slogg")
    )
    smass = getattr(target_res, "stellar_mass_solar", None)
    dor: float | None = None
    if smass is not None and srad is not None and smass > 0 and srad > 0 and period > 0:
        dor = round(4.2085 * (float(smass) ** (1.0 / 3.0)) * (period ** (2.0 / 3.0)) / float(srad), 4)
    elif slogg is not None and srad is not None and srad > 0 and period > 0:
        g_si = 0.01 * (10.0 ** float(slogg))
        p_sec = period * 86400.0
        r_m = float(srad) * 6.957e8
        val = (g_si * (p_sec ** 2)) / (4.0 * (math.pi ** 2) * r_m)
        if val > 0:
            dor = round(val ** (1.0 / 3.0), 4)

    return {
        "koi_period": round(period, 6),
        "koi_duration": round(duration, 4),
        "koi_depth": round(depth_ppm, 2),
        "koi_model_snr": round(snr, 3),
        "koi_impact": None,
        "koi_ror": ror,
        "koi_dor": dor,
        "duty_cycle": duty_cycle,
        "koi_steff": float(teff) if teff is not None else None,
        "koi_slogg": float(slogg) if slogg is not None else None,
        "koi_srad": float(srad) if srad is not None else None,
        "koi_kepmag": (koi_entry or {}).get("koi_kepmag"),
    }


def run_detection_analysis(
    target_id: str,
    *,
    mission: MissionType = MissionType.KEPLER,
    cadence: CadenceType = CadenceType.LONG,
    product_filename: str | None = None,
    flux_channel: str = "pdcsap",
    quality_mask_mode: str = "default",
    normalization_mode: str = "median",
    sigma_upper: float = 4.5,
    sigma_lower: float | None = 8.0,
    protect_coherent_dips: bool = True,
    detrend_method: str = "savgol",
    detrend_window_cadences: int = 101,
    detrend_window_hours: float | None = None,
    detrend_iterations: int = 3,
    period_days: float | None = None,
    epoch_bjd: float | None = None,
    transit_duration_hours: float | None = None,
    run_bls_search: bool = True,
    save_outputs: bool = True,
    max_points: int = 2500,
    force_refresh: bool = False,
    ml_model_name: str = "random_forest",
    ml_run_id: str = "latest",
    stage_cb: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Acquire observation, preprocess photometry, search periodic transits with BLS, and classify with ML."""
    cleaned = validate_identifier(target_id)
    _emit_stage(
        stage_cb,
        "resolving_target_and_acquiring_fits",
        15,
        f"Resolving {cleaned} across NASA Exoplanet Archive TAP and MAST CAOM",
    )

    acq = NasaDataAcquisitionService()
    target_res, downloads = acq.download_observations(
        cleaned,
        mission=mission,
        cadence=cadence,
        max_files=1,
        force_refresh=force_refresh,
        product_filename=product_filename,
    )
    if not downloads:
        raise ObservationUnavailableError(
            f"No downloadable light-curve FITS available for {target_res.canonical_name}"
        )

    first = downloads[0]
    if period_days is None and not run_bls_search and target_res.planets:
        observable_periods = sorted(
            float(p.pl_orbper_days)
            for p in target_res.planets
            if p.pl_orbper_days and p.pl_orbper_days > 0.05
        )
        if observable_periods:
            period_days = observable_periods[0]

    _emit_stage(
        stage_cb,
        "running_photometric_preprocessing_and_bls",
        50,
        f"Preprocessing {first.filename} ({flux_channel.upper()}, {detrend_method}) and running BLS search",
    )

    cfg = PreprocessingConfig(
        flux_channel=flux_channel,
        quality_mask_mode=quality_mask_mode,
        normalization_mode=normalization_mode,
        sigma_upper=sigma_upper,
        sigma_lower=sigma_lower,
        protect_coherent_dips=protect_coherent_dips,
        detrend_method=detrend_method,
        detrend_window_cadences=detrend_window_cadences,
        detrend_window_hours=detrend_window_hours,
        detrend_iterations=detrend_iterations,
        period_days=period_days,
        epoch_bjd=epoch_bjd,
        transit_duration_hours=transit_duration_hours,
        run_bls_search=run_bls_search,
    )

    preprocessor = PhotometricPreprocessor()
    prep_result = preprocessor.run_on_fits(
        Path(first.local_fits_path),
        config=cfg,
        save_outputs=save_outputs,
    )

    _emit_stage(
        stage_cb,
        "extracting_signals_and_running_ml_classification",
        82,
        "Extracting canonical phase-folded views and running ML vetting classifiers",
    )

    _ensure_ml_importable()
    from ml.preprocessing.cnn_representations import (
        CANONICAL_CNN_PREPROCESSING_SPEC,
        build_cnn_lightcurve_views,
    )

    cnn_views: list[list[float]] | None = None
    cnn_preprocessing_parity: str | None = None
    ti = prep_result.transit_inspection

    if ti is not None:
        try:
            view_len = int(CANONICAL_CNN_PREPROCESSING_SPEC["view_length"])
            if _matches_canonical_cnn_config(cfg, CANONICAL_CNN_PREPROCESSING_SPEC):
                cnn_source_prep = prep_result
                cnn_preprocessing_parity = "canonical_match"
            else:
                cnn_cfg = PreprocessingConfig(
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
                    period_days=ti.period_days,
                    epoch_bjd=ti.epoch_bjd,
                    transit_duration_hours=ti.duration_hours,
                    run_bls_search=False,
                )
                cnn_source_prep = preprocessor.run_on_fits(
                    Path(first.local_fits_path),
                    config=cnn_cfg,
                    save_outputs=False,
                )
                cnn_preprocessing_parity = "recomputed_with_canonical_spec"

            cnn_views = build_cnn_lightcurve_views(
                time=cnn_source_prep.processed_time,
                detrended_flux=cnn_source_prep.processed_flux,
                period_days=ti.period_days,
                epoch_bkjd=ti.epoch_bjd,
                duration_hours=ti.duration_hours,
                view_length=view_len,
            )
        except Exception as exc:
            logger.warning("Skipping CNN view extraction", extra={"structured": {"detail": str(exc)}})

    ml_classification: dict[str, Any] = {
        "status": "skipped",
        "run_id": ml_run_id,
        "tabular_model_name": ml_model_name,
        "cnn_preprocessing_parity": cnn_preprocessing_parity,
        "extracted_features": None,
        "tabular_prediction": None,
        "cnn_prediction": None,
        "consensus": None,
        "error": None,
    }

    if ti is not None:
        koi_entry: dict[str, Any] | None = None
        if target_res.kic_id is not None:
            try:
                kois = fetch_kois_for_target(kic_id=target_res.kic_id)
                if kois:
                    koi_entry = min(
                        kois,
                        key=lambda k: abs(float(k.get("koi_period") or 1e9) - ti.period_days),
                    )
            except Exception:
                koi_entry = None

        extracted_features = _build_extracted_signal_features(
            transit_inspection=ti,
            target_res=target_res,
            koi_entry=koi_entry,
        )
        ml_classification["extracted_features"] = extracted_features

        errors_list: list[str] = []
        tab_pred: dict[str, Any] | None = None
        cnn_pred: dict[str, Any] | None = None

        try:
            tab_pred = predict_transit(
                model_name=ml_model_name,
                run_id=ml_run_id,
                features=extracted_features,
                feature_track="bls_photometric",
                mission_hint=mission.value,
            )
            tab_pred["target_identifier"] = target_res.canonical_name
            if not tab_pred.get("input_source"):
                tab_pred["input_source"] = "bls_photometric_9feat_parity"
            ml_classification["tabular_prediction"] = tab_pred
        except ApiDomainError as exc:
            errors_list.append(f"{ml_model_name}: {exc.message}")
        except Exception as exc:
            errors_list.append(f"{ml_model_name}: {exc}")

        if cnn_views is not None:
            try:
                cnn_pred = predict_transit(
                    model_name="cnn_1d",
                    run_id=ml_run_id,
                    lightcurve_channels=cnn_views,
                    mission_hint=mission.value,
                )
                cnn_pred["target_identifier"] = target_res.canonical_name
                cnn_pred["input_source"] = f"canonical_phase_folded_fits:{first.filename}"
                ml_classification["cnn_prediction"] = cnn_pred
            except ApiDomainError as exc:
                errors_list.append(f"cnn_1d: {exc.message}")
            except Exception as exc:
                errors_list.append(f"cnn_1d: {exc}")

        if tab_pred is not None or cnn_pred is not None:
            ml_classification["status"] = "completed"
            if tab_pred is not None and cnn_pred is not None:
                agree = tab_pred["predicted_class"] == cnn_pred["predicted_class"]
                avg_score = 0.5 * (tab_pred["ranking_score"] + cnn_pred["ranking_score"])
                ml_classification["consensus"] = {
                    "models_agree": agree,
                    "combined_mean_score": round(avg_score, 6),
                    "primary_label": tab_pred["predicted_label"],
                    "tabular_label": tab_pred["predicted_label"],
                    "cnn_label": cnn_pred["predicted_label"],
                    "signal_detected_by_bls": bool(ti.signal_detected),
                }
            if errors_list:
                ml_classification["error"] = "; ".join(errors_list)
        else:
            ml_classification["status"] = "unavailable"
            ml_classification["error"] = "; ".join(errors_list) or "ML model artifacts unavailable."
    else:
        ml_classification["status"] = "skipped"
        ml_classification["error"] = "No periodic transit inspection was available to classify."

    _emit_stage(stage_cb, "completed", 100, "Analysis and ML classification complete")

    logger.info(
        "Detection analysis finished",
        extra={
            "structured": {
                "target": target_res.canonical_name,
                "filename": first.filename,
                "signal_detected": ti.signal_detected if ti else False,
                "ml_status": ml_classification["status"],
            }
        },
    )

    return {
        "target": target_res.to_dict(),
        "download": first.to_dict(),
        "preprocessing": prep_result.to_dict(max_points=max_points),
        "cnn_lightcurve_channels": cnn_views,
        "ml_classification": ml_classification,
    }


def submit_detection_job(params: dict[str, Any]) -> AnalysisJob:
    """Queue a non-blocking transit detection job on the bounded thread pool."""
    target_id = validate_identifier(str(params["target_id"]))
    manager = get_job_manager()

    def _task(stage_cb: Callable[..., None]) -> dict[str, Any]:
        return run_detection_analysis(
            target_id,
            mission=MissionType(params.get("mission", "Kepler")),
            cadence=CadenceType(params.get("cadence", "long")),
            product_filename=params.get("product_filename"),
            flux_channel=params.get("flux_channel", "pdcsap"),
            quality_mask_mode=params.get("quality_mask_mode", "default"),
            normalization_mode=params.get("normalization_mode", "median"),
            sigma_upper=float(params.get("sigma_upper", 4.5)),
            sigma_lower=params.get("sigma_lower", 8.0),
            protect_coherent_dips=bool(params.get("protect_coherent_dips", True)),
            detrend_method=params.get("detrend_method", "savgol"),
            detrend_window_cadences=int(params.get("detrend_window_cadences", 101)),
            detrend_window_hours=params.get("detrend_window_hours"),
            detrend_iterations=int(params.get("detrend_iterations", 3)),
            period_days=params.get("period_days"),
            epoch_bjd=params.get("epoch_bjd"),
            transit_duration_hours=params.get("transit_duration_hours"),
            run_bls_search=bool(params.get("run_bls_search", True)),
            save_outputs=bool(params.get("save_outputs", True)),
            max_points=int(params.get("max_points", 2500)),
            force_refresh=bool(params.get("force_refresh", False)),
            ml_model_name=str(params.get("ml_model_name", "random_forest")),
            ml_run_id=str(params.get("ml_run_id", "latest")),
            stage_cb=stage_cb,
        )

    return manager.submit(
        job_type="transit_detection_analysis",
        target=target_id,
        fn=_task,
        metadata={
            "mission": str(params.get("mission", "Kepler")),
            "cadence": str(params.get("cadence", "long")),
            "detrend_method": str(params.get("detrend_method", "savgol")),
            "ml_model_name": str(params.get("ml_model_name", "random_forest")),
        },
    )


def get_detection_job_status(job_id: str) -> AnalysisJob | None:
    return get_job_manager().get(job_id)
