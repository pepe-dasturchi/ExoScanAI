"""JSON CLI bridge invoking EXO-SCAN backend service layer from Node preview server or scripts."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from app.acquisition.exceptions import ExoScanAcquisitionError
from app.acquisition.models import CadenceType, MissionType
from app.config import get_settings
from app.core.cache import get_api_cache
from app.core.errors import ApiDomainError, build_error_payload, map_acquisition_error
from app.core.logging import setup_logging
from app.db.session import check_database_connection
from app.services.detection_service import (
    get_detection_job_status,
    run_detection_analysis,
    submit_detection_job,
)
from app.services.lightcurve_service import get_target_lightcurve
from app.services.ml_inference_service import list_experiments, list_models, predict_transit
from app.services.target_service import get_target_profile, list_candidates, search_targets


def _emit(status_code: int, payload: dict[str, Any]) -> int:
    print(json.dumps({"status_code": status_code, "payload": payload}))
    return 0


def main(argv: list[str] | None = None) -> int:
    setup_logging("WARNING")
    parser = argparse.ArgumentParser(description="EXO-SCAN backend service bridge")
    parser.add_argument("action", choices=[
        "health",
        "search_targets",
        "get_target",
        "get_lightcurve",
        "analyze_detection",
        "job_status",
        "list_candidates",
        "list_models",
        "predict",
        "list_experiments",
    ])
    parser.add_argument("--payload-json", default="{}")
    args = parser.parse_args(argv)

    try:
        req = json.loads(args.payload_json)
        if not isinstance(req, dict):
            raise ApiDomainError(400, "INVALID_REQUEST_BODY", "Request payload must be a JSON object.")

        if args.action == "health":
            settings = get_settings()
            available_models: list[str] = []
            try:
                available_models = [m["model_name"] for m in list_models("latest").get("models", [])]
            except ApiDomainError:
                available_models = []
            return _emit(200, {
                "status": "ok",
                "service": "exo-scan-backend",
                "version": "0.2.0",
                "database_connected": check_database_connection(settings.database_url),
                "ml_artifacts_ready": len(available_models) > 0,
                "available_models": available_models,
                "cache_stats": get_api_cache().stats(),
            })

        if args.action == "search_targets":
            q = str(req.get("q", ""))
            limit = int(req.get("limit", 20))
            return _emit(200, search_targets(q, limit=limit))

        if args.action == "get_target":
            target_id = str(req.get("target_id", ""))
            include_products = bool(req.get("include_products", True))
            return _emit(200, get_target_profile(target_id, include_products=include_products))

        if args.action == "get_lightcurve":
            return _emit(200, get_target_lightcurve(
                str(req.get("target_id", "")),
                mission=MissionType(str(req.get("mission", "Kepler"))),
                cadence=CadenceType(str(req.get("cadence", "long"))),
                product_filename=req.get("product_filename"),
                max_points=int(req.get("max_points", 2500)),
                force_refresh=bool(req.get("force_refresh", False)),
            ))

        if args.action == "analyze_detection":
            if bool(req.get("async_mode", True)):
                job = submit_detection_job(req)
                return _emit(202, {
                    "job_id": job.job_id,
                    "status": job.status.value,
                    "target": job.target,
                    "status_url": f"/api/detection/jobs/{job.job_id}",
                    "progress_stage": job.progress_stage,
                    "progress_percent": job.progress_percent,
                    "progress_detail": job.progress_detail,
                    "created_at_utc": job.created_at_utc,
                })

            def _bridge_stage_cb(stage: str, percent: int = 0, detail: str = "") -> None:
                sys.stderr.write(
                    f"EXO_SCAN_PROGRESS:{json.dumps({'stage': stage, 'percent': percent, 'detail': detail})}\n"
                )
                sys.stderr.flush()

            return _emit(200, run_detection_analysis(
                str(req.get("target_id", "")),
                mission=MissionType(str(req.get("mission", "Kepler"))),
                cadence=CadenceType(str(req.get("cadence", "long"))),
                product_filename=req.get("product_filename"),
                flux_channel=str(req.get("flux_channel", "pdcsap")),
                quality_mask_mode=str(req.get("quality_mask_mode", "default")),
                normalization_mode=str(req.get("normalization_mode", "median")),
                sigma_upper=float(req.get("sigma_upper", 4.5)),
                sigma_lower=req.get("sigma_lower", 8.0),
                protect_coherent_dips=bool(req.get("protect_coherent_dips", True)),
                detrend_method=str(req.get("detrend_method", "savgol")),
                detrend_window_cadences=int(req.get("detrend_window_cadences", 101)),
                detrend_window_hours=req.get("detrend_window_hours"),
                detrend_iterations=int(req.get("detrend_iterations", 3)),
                period_days=req.get("period_days"),
                epoch_bjd=req.get("epoch_bjd"),
                transit_duration_hours=req.get("transit_duration_hours"),
                run_bls_search=bool(req.get("run_bls_search", True)),
                save_outputs=bool(req.get("save_outputs", True)),
                max_points=int(req.get("max_points", 2500)),
                force_refresh=bool(req.get("force_refresh", False)),
                ml_model_name=str(req.get("ml_model_name", "random_forest")),
                ml_run_id=str(req.get("ml_run_id", "latest")),
                stage_cb=_bridge_stage_cb,
            ))

        if args.action == "job_status":
            job = get_detection_job_status(str(req.get("job_id", "")))
            if job is None:
                raise ApiDomainError(404, "JOB_NOT_FOUND", "Detection job not found.")
            return _emit(200, job.to_dict())

        if args.action == "list_candidates":
            return _emit(200, list_candidates(
                disposition=str(req.get("disposition", "ALL")),
                min_snr=req.get("min_snr"),
                max_period=req.get("max_period"),
                limit=int(req.get("limit", 50)),
                offset=int(req.get("offset", 0)),
            ))

        if args.action == "list_models":
            return _emit(200, list_models(run_id=str(req.get("run_id", "latest"))))

        if args.action == "predict":
            return _emit(200, predict_transit(
                model_name=str(req.get("model_name", "random_forest")),
                run_id=str(req.get("run_id", "latest")),
                target_id=req.get("target_id"),
                kepoi_name=req.get("kepoi_name"),
                features=req.get("features"),
                lightcurve_channels=req.get("lightcurve_channels"),
                feature_track=str(req.get("feature_track", "auto")),
                mission_hint=req.get("mission_hint"),
            ))

        if args.action == "list_experiments":
            return _emit(200, list_experiments(run_id=req.get("run_id")))

        raise ApiDomainError(400, "UNKNOWN_ACTION", f"Unsupported action {args.action!r}")

    except ApiDomainError as exc:
        return _emit(exc.status_code, build_error_payload(code=exc.code, message=exc.message, status_code=exc.status_code, details=exc.details))
    except ExoScanAcquisitionError as exc:
        mapped = map_acquisition_error(exc)
        return _emit(mapped.status_code, build_error_payload(code=mapped.code, message=mapped.message, status_code=mapped.status_code))
    except Exception:
        return _emit(
            500,
            build_error_payload(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                status_code=500,
            ),
        )


if __name__ == "__main__":
    sys.exit(main())
