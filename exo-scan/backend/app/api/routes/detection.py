"""FastAPI endpoints for photometric transit preprocessing and asynchronous detection analysis."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Path, status
from fastapi.responses import JSONResponse

from app.acquisition.models import CadenceType, MissionType
from app.core.errors import ApiDomainError
from app.schemas.common import ErrorResponse
from app.schemas.lightcurves import (
    DetectionAnalyzeRequest,
    DetectionJobAcceptedResponse,
    DetectionJobStatusResponse,
)
from app.services.detection_service import (
    get_detection_job_status,
    run_detection_analysis,
    submit_detection_job,
)

router = APIRouter(prefix="/api/detection", tags=["detection"])


@router.post(
    "/analyze",
    responses={
        200: {"description": "Synchronous analysis complete (async_mode=false)"},
        202: {"model": DetectionJobAcceptedResponse, "description": "Asynchronous analysis job queued"},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Run photometric preprocessing and transit signal detection",
    description=(
        "Downloads (if not cached) and runs the 9-stage photometric pipeline, iterative Savitzky-Golay detrending, "
        "CDPP/MAD noise diagnostics, and BLS/ephemeris phase folding. Defaults to non-blocking async_mode=true (202 Accepted)."
    ),
)
async def api_analyze_detection(req: DetectionAnalyzeRequest) -> Any:
    if req.async_mode:
        job = submit_detection_job(req.model_dump(mode="json"))
        payload = {
            "job_id": job.job_id,
            "status": job.status.value,
            "target": job.target,
            "status_url": f"/api/detection/jobs/{job.job_id}",
            "progress_stage": job.progress_stage,
            "progress_percent": job.progress_percent,
            "progress_detail": job.progress_detail,
            "created_at_utc": job.created_at_utc,
        }
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload)

    return await asyncio.to_thread(
        run_detection_analysis,
        req.target_id,
        mission=MissionType(req.mission.value),
        cadence=CadenceType(req.cadence.value),
        product_filename=req.product_filename,
        flux_channel=req.flux_channel,
        quality_mask_mode=req.quality_mask_mode,
        normalization_mode=req.normalization_mode,
        sigma_upper=req.sigma_upper,
        sigma_lower=req.sigma_lower,
        protect_coherent_dips=req.protect_coherent_dips,
        detrend_method=req.detrend_method,
        detrend_window_cadences=req.detrend_window_cadences,
        detrend_window_hours=req.detrend_window_hours,
        detrend_iterations=req.detrend_iterations,
        period_days=req.period_days,
        epoch_bjd=req.epoch_bjd,
        transit_duration_hours=req.transit_duration_hours,
        run_bls_search=req.run_bls_search,
        save_outputs=req.save_outputs,
        max_points=req.max_points,
        force_refresh=req.force_refresh,
        ml_model_name=req.ml_model_name,
        ml_run_id=req.ml_run_id,
    )


@router.get(
    "/jobs/{job_id}",
    response_model=DetectionJobStatusResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Poll asynchronous transit detection job status",
    description="Returns current progress stage, status (queued/running/completed/failed), and full preprocessing/transit output when completed.",
)
async def api_get_detection_job(
    job_id: str = Path(..., pattern=r"^[a-f0-9]{8,32}$"),
) -> dict[str, Any]:
    job = get_detection_job_status(job_id)
    if job is None:
        raise ApiDomainError(status_code=404, code="JOB_NOT_FOUND", message=f"Detection job {job_id!r} not found.")
    return job.to_dict()
