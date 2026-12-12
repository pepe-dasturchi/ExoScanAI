"""Shared Pydantic schemas for health checks, errors, and pagination."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    code: str = Field(..., examples=["TARGET_NOT_FOUND"])
    message: str = Field(..., examples=["No target found for identifier 'Kepler-999999'."])
    status_code: int = Field(..., examples=[404])
    request_id: str = Field(..., examples=["a1b2c3d4e5f6"])
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "service": "exo-scan-backend",
                "version": "0.2.0",
                "database_connected": False,
                "ml_artifacts_ready": True,
                "available_models": ["logistic_regression", "random_forest", "xgboost", "cnn_1d"],
                "cache_stats": {"entries": 3, "max_entries": 256, "hits": 12, "misses": 4},
            }
        }
    )

    status: str
    service: str
    version: str
    database_connected: bool
    ml_artifacts_ready: bool
    available_models: list[str]
    cache_stats: dict[str, Any]
