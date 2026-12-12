"""Pydantic v2 schemas for photometric light curve retrieval and transit detection."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.acquisition.models import CadenceType, MissionType


class LightCurveResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "target": {"canonical_name": "Kepler-10", "kic_id": 11904151},
                "cache_hit": True,
                "lightcurve": {
                    "filename": "kplr011904151-2009166043257_llc.fits",
                    "mission": "Kepler",
                    "valid_cadences": 1624,
                    "time": [131.512, 131.532],
                    "pdcsap_flux": [1039420.1, 1039398.4],
                },
            }
        }
    )

    target: dict[str, Any]
    cache_hit: bool
    provenance: dict[str, Any]
    lightcurve: dict[str, Any]
    available_products: list[dict[str, Any]] = Field(default_factory=list)


class DetectionAnalyzeRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "target_id": "Kepler-10",
                "mission": "Kepler",
                "cadence": "long",
                "flux_channel": "pdcsap",
                "detrend_method": "savgol",
                "detrend_window_cadences": 101,
                "period_days": 0.837491,
                "run_bls_search": True,
                "async_mode": True,
            }
        }
    )

    target_id: str = Field(..., min_length=2, max_length=64)
    mission: MissionType = MissionType.KEPLER
    cadence: CadenceType = CadenceType.LONG
    product_filename: str | None = Field(default=None, min_length=4, max_length=128)
    flux_channel: Literal["pdcsap", "sap"] = "pdcsap"
    quality_mask_mode: Literal["default", "hard", "hardest", "none"] = "default"
    normalization_mode: Literal["median", "mean", "ppm"] = "median"
    sigma_upper: float = Field(default=4.5, ge=1.5, le=20.0)
    sigma_lower: float | None = Field(default=8.0, ge=2.0, le=30.0)
    protect_coherent_dips: bool = True
    detrend_method: Literal["savgol", "running_median", "none"] = "savgol"
    detrend_window_cadences: int = Field(default=101, ge=11, le=1001)
    detrend_window_hours: float | None = Field(default=None, ge=2.0, le=240.0)
    detrend_iterations: int = Field(default=3, ge=1, le=10)
    period_days: float | None = Field(default=None, gt=0.05, le=1000.0)
    epoch_bjd: float | None = None
    transit_duration_hours: float | None = Field(default=None, gt=0.1, le=72.0)
    run_bls_search: bool = True
    save_outputs: bool = True
    max_points: int = Field(default=2500, ge=100, le=10000)
    force_refresh: bool = False
    async_mode: bool = True
    ml_model_name: Literal["logistic_regression", "random_forest", "xgboost"] = "random_forest"
    ml_run_id: str = Field(default="latest", pattern=r"^[A-Za-z0-9_-]{1,32}$")

    @field_validator("detrend_window_cadences")
    @classmethod
    def ensure_odd_window(cls, value: int) -> int:
        return value if value % 2 == 1 else value + 1


class DetectionJobAcceptedResponse(BaseModel):
    job_id: str
    status: str
    target: str
    status_url: str
    progress_stage: str
    progress_percent: int = 0
    progress_detail: str | None = None
    created_at_utc: str


class DetectionJobStatusResponse(BaseModel):
    job_id: str
    job_type: str
    target: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at_utc: str
    updated_at_utc: str
    progress_stage: str
    progress_percent: int = 0
    progress_detail: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
