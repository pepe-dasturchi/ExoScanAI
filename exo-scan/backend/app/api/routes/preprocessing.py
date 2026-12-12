"""FastAPI endpoints for running the reproducible photometric preprocessing pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.acquisition.exceptions import ExoScanAcquisitionError
from app.config import get_settings
from app.core.errors import ApiDomainError, map_acquisition_error
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig

router = APIRouter(prefix="/api/v1/preprocessing", tags=["preprocessing"])

_FITS_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{5,128}\.fits$")


class PreprocessRequest(BaseModel):
    fits_filename: str = Field(..., min_length=6, max_length=128)
    flux_channel: Literal["pdcsap", "sap"] = "pdcsap"
    quality_mask_mode: Literal["default", "hard", "hardest", "none"] = "default"
    normalization_mode: Literal["median", "mean", "ppm"] = "median"
    sigma_upper: float = Field(default=4.5, ge=1.5, le=20.0)
    sigma_lower: float | None = Field(default=8.0, ge=2.0, le=30.0)
    protect_coherent_dips: bool = True
    detrend_method: Literal["savgol", "running_median", "none"] = "savgol"
    detrend_window_cadences: int = Field(default=101, ge=11, le=1001)
    detrend_polyorder: int = Field(default=2, ge=1, le=5)
    detrend_iterations: int = Field(default=3, ge=1, le=10)
    period_days: float | None = Field(default=None, gt=0.05, le=1000.0)
    epoch_bjd: float | None = None
    transit_duration_hours: float | None = Field(default=None, gt=0.1, le=72.0)
    run_bls_search: bool = True
    save_outputs: bool = True
    max_points: int = Field(default=2500, ge=100, le=10000)


def _find_cached_fits(filename: str) -> Path:
    candidate = filename.strip()
    if "/" in candidate or "\\" in candidate or ".." in candidate or not _FITS_NAME_RE.match(candidate):
        raise ApiDomainError(
            status_code=400,
            code="INVALID_FITS_FILENAME",
            message="fits_filename must be a plain .fits filename containing only alphanumeric, '.', '_', or '-' characters.",
        )
    settings = get_settings()
    raw_root = settings.raw_dir.resolve()
    for match in raw_root.rglob(candidate):
        resolved = match.resolve()
        if str(resolved).startswith(str(raw_root) + "/") and resolved.is_file():
            return resolved
    raise ApiDomainError(
        status_code=404,
        code="FITS_NOT_FOUND",
        message=f"Cached FITS file {candidate!r} not found in data/raw.",
    )


@router.post("/run")
def run_preprocessing(req: PreprocessRequest) -> dict[str, Any]:
    fits_path = _find_cached_fits(req.fits_filename)
    cfg = PreprocessingConfig(
        flux_channel=req.flux_channel,
        quality_mask_mode=req.quality_mask_mode,
        normalization_mode=req.normalization_mode,
        sigma_upper=req.sigma_upper,
        sigma_lower=req.sigma_lower,
        protect_coherent_dips=req.protect_coherent_dips,
        detrend_method=req.detrend_method,
        detrend_window_cadences=req.detrend_window_cadences,
        detrend_polyorder=req.detrend_polyorder,
        detrend_iterations=req.detrend_iterations,
        period_days=req.period_days,
        epoch_bjd=req.epoch_bjd,
        transit_duration_hours=req.transit_duration_hours,
        run_bls_search=req.run_bls_search,
    )
    try:
        result = PhotometricPreprocessor().run_on_fits(
            fits_path, config=cfg, save_outputs=req.save_outputs
        )
        return {"preprocessing": result.to_dict(max_points=req.max_points)}
    except ExoScanAcquisitionError as exc:
        raise map_acquisition_error(exc) from exc
