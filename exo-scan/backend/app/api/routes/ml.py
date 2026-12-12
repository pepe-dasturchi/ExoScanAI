"""FastAPI endpoints for ML model inventory, live transit inference, and experiment tracking."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query

from app.schemas.common import ErrorResponse
from app.schemas.ml import (
    ExperimentsResponse,
    ModelsListResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.services.ml_inference_service import list_experiments, list_models, predict_transit

router = APIRouter(prefix="/api", tags=["ml & experiments"])


@router.get(
    "/models",
    response_model=ModelsListResponse,
    responses={404: {"model": ErrorResponse}},
    summary="List saved trained ML model artifacts",
    description="Returns all trained EXO-SCAN models (Logistic Regression, Random Forest, XGBoost, 1D-CNN) with artifact paths, hyperparameters, and test metrics.",
)
async def api_list_models(
    run_id: str = Query(default="latest", pattern=r"^[A-Za-z0-9_-]{1,32}$"),
) -> dict[str, object]:
    return await asyncio.to_thread(list_models, run_id=run_id)


@router.post(
    "/predictions",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Run exoplanet transit vs false-positive ML inference",
    description=(
        "Loads the requested saved model artifact and evaluates either physical KOI observables or 3-channel phase-folded "
        "Kepler light curves. Output ranking scores are explicitly uncalibrated."
    ),
)
async def api_predict_transit(req: PredictionRequest) -> dict[str, object]:
    return await asyncio.to_thread(
        predict_transit,
        model_name=req.model_name,
        run_id=req.run_id,
        target_id=req.target_id,
        kepoi_name=req.kepoi_name,
        features=req.features,
        lightcurve_channels=req.lightcurve_channels,
        feature_track=req.feature_track,
        mission_hint=req.mission_hint,
    )


@router.get(
    "/experiments",
    response_model=ExperimentsResponse,
    responses={404: {"model": ErrorResponse}},
    summary="List ML experiment runs and evaluation comparison metrics",
    description="Returns documented experiment runs, star-grouped split counts, precision/recall/F1/PR-AUC metrics with bootstrap CIs, confusion matrices, and calibration diagnostics.",
)
async def api_list_experiments(
    run_id: str | None = Query(default=None, pattern=r"^[A-Za-z0-9_-]{1,32}$"),
) -> dict[str, object]:
    return await asyncio.to_thread(list_experiments, run_id=run_id)
