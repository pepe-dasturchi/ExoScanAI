"""FastAPI endpoints for non-blocking Kepler/MAST light-curve acquisition and inspection."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Path, Query

from app.acquisition.models import CadenceType, MissionType
from app.schemas.common import ErrorResponse
from app.schemas.lightcurves import LightCurveResponse
from app.services.lightcurve_service import get_target_lightcurve

router = APIRouter(prefix="/api/lightcurves", tags=["lightcurves"])


@router.get(
    "/{target_id}",
    response_model=LightCurveResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Retrieve photometric light curve time series",
    description=(
        "Returns cached or freshly downloaded NASA MAST FITS light-curve time series (PDCSAP_FLUX, SAP_FLUX, QUALITY) "
        "with SHA-256 provenance without blocking the server event loop."
    ),
)
async def api_get_lightcurve(
    target_id: str = Path(..., min_length=2, max_length=64),
    mission: MissionType = Query(default=MissionType.KEPLER),
    cadence: CadenceType = Query(default=CadenceType.LONG),
    product_filename: str | None = Query(default=None, min_length=4, max_length=128),
    max_points: int = Query(default=2500, ge=50, le=10000),
    force_refresh: bool = Query(default=False),
) -> dict[str, object]:
    return await asyncio.to_thread(
        get_target_lightcurve,
        target_id,
        mission=mission,
        cadence=cadence,
        product_filename=product_filename,
        max_points=max_points,
        force_refresh=force_refresh,
    )
