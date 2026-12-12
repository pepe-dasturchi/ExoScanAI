"""Health, readiness, cache telemetry, and ML artifact availability endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.core.cache import get_api_cache
from app.core.errors import ApiDomainError
from app.db.session import check_database_connection
from app.schemas.common import ErrorResponse, HealthResponse
from app.services.ml_inference_service import list_models

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={500: {"model": ErrorResponse}},
    summary="Service health and scientific dependency readiness",
    description="Reports PostgreSQL connectivity, saved ML artifact readiness, and in-memory TTL cache statistics.",
)
async def health_check() -> dict[str, object]:
    settings = get_settings()
    db_ok = check_database_connection(settings.database_url)
    available_models: list[str] = []
    try:
        models_info = list_models("latest")
        available_models = [m["model_name"] for m in models_info.get("models", [])]
    except ApiDomainError:
        available_models = []

    return {
        "status": "ok",
        "service": "exo-scan-backend",
        "version": "0.2.0",
        "database_connected": db_ok,
        "ml_artifacts_ready": len(available_models) > 0,
        "available_models": available_models,
        "cache_stats": get_api_cache().stats(),
    }
