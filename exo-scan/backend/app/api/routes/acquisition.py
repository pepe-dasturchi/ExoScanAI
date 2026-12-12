"""FastAPI routes for NASA astronomical target search, download, and light curve inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from app.acquisition import (
    CadenceType,
    ExoScanAcquisitionError,
    MissionType,
    NasaDataAcquisitionService,
)
from app.core.errors import map_acquisition_error

router = APIRouter(prefix="/api/v1/acquisition", tags=["acquisition"])


class DownloadRequest(BaseModel):
    target: str = Field(..., min_length=2, max_length=64)
    mission: MissionType = MissionType.KEPLER
    cadence: CadenceType = CadenceType.LONG
    max_files: int = Field(default=1, ge=1, le=20)
    force_refresh: bool = False
    product_filename: str | None = None
    include_series: bool = True
    max_points: int = Field(default=2500, ge=50, le=10000)


@router.get("/seed-targets")
def get_seed_targets() -> dict[str, Any]:
    service = NasaDataAcquisitionService()
    return {"seed_targets": service.load_seed_targets()}


@router.get("/search")
def search_target(target: str = Query(..., min_length=2, max_length=64)) -> dict[str, Any]:
    service = NasaDataAcquisitionService()
    try:
        res = service.search_target(target)
        return {"target": res.to_dict()}
    except ExoScanAcquisitionError as exc:
        raise map_acquisition_error(exc) from exc


@router.get("/observations")
def list_observations(
    target: str = Query(..., min_length=2, max_length=64),
    mission: MissionType = Query(default=MissionType.KEPLER),
    cadence: CadenceType = Query(default=CadenceType.LONG),
) -> dict[str, Any]:
    service = NasaDataAcquisitionService()
    try:
        res, observations, products = service.list_products(
            target, mission=mission, cadence=cadence
        )
        return {
            "target": res.to_dict(),
            "observations": [o.to_dict() for o in observations],
            "products": [p.to_dict() for p in products],
        }
    except ExoScanAcquisitionError as exc:
        raise map_acquisition_error(exc) from exc


@router.post("/download")
def download_observations(req: DownloadRequest) -> dict[str, Any]:
    service = NasaDataAcquisitionService()
    try:
        res, downloads = service.download_observations(
            req.target,
            mission=req.mission,
            cadence=req.cadence,
            max_files=req.max_files,
            force_refresh=req.force_refresh,
            product_filename=req.product_filename,
        )
        payload: dict[str, Any] = {
            "target": res.to_dict(),
            "downloads": [d.to_dict() for d in downloads],
        }
        if req.include_series and downloads:
            lc = service.load_lightcurve(Path(downloads[0].local_fits_path))
            lc_dict = lc.to_dict()
            n = len(lc_dict["time"])
            if n > req.max_points:
                step = max(1, n // req.max_points)
                lc_dict["time"] = lc_dict["time"][::step]
                lc_dict["pdcsap_flux"] = lc_dict["pdcsap_flux"][::step]
                lc_dict["pdcsap_flux_err"] = lc_dict["pdcsap_flux_err"][::step]
                lc_dict["sap_flux"] = lc_dict["sap_flux"][::step]
                lc_dict["quality"] = lc_dict["quality"][::step]
                lc_dict["downsampled_step"] = step
            payload["lightcurve"] = lc_dict
        return payload
    except ExoScanAcquisitionError as exc:
        raise map_acquisition_error(exc) from exc
