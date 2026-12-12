"""FastAPI application factory for the EXO-SCAN scientific backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.acquisition import router as acquisition_router
from app.api.routes.detection import router as detection_router
from app.api.routes.health import router as health_router
from app.api.routes.lightcurves import router as lightcurves_router
from app.api.routes.ml import router as ml_router
from app.api.routes.preprocessing import router as preprocessing_router
from app.api.routes.targets import router as targets_router
from app.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import get_logger, reset_request_id, set_request_id, setup_logging
from app.services.ml_inference_service import warmup_models

logger = get_logger("http")

OPENAPI_TAGS = [
    {"name": "health", "description": "Service readiness, PostgreSQL status, cache stats, and ML artifact availability."},
    {"name": "targets & candidates", "description": "Search NASA Exoplanet Archive targets, inspect target dossiers, and query KOI candidates."},
    {"name": "lightcurves", "description": "Non-blocking retrieval of Kepler/MAST FITS photometric time series and SHA-256 provenance."},
    {"name": "detection", "description": "9-stage photometric preprocessing, BLS transit search, and async job status polling."},
    {"name": "ml & experiments", "description": "Saved model registry, live transit vs false-positive inference, and experiment benchmarks."},
]


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    warmed = warmup_models(run_id="latest")
    logger.info(
        "Completed ML artifact warmup",
        extra={"structured": {"warmed_models": warmed}},
    )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    app = FastAPI(
        title="EXO-SCAN Scientific API",
        version="0.2.0",
        description=(
            "FastAPI backend connecting NASA MAST & Exoplanet Archive data acquisition, "
            "photometric transit preprocessing, and experimental exoplanet ML inference."
        ),
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=_lifespan,
    )

    allow_credentials = "*" not in settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def structured_request_logging(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = set_request_id(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            response.headers["X-Frame-Options"] = "DENY"
            logger.info(
                "HTTP request completed",
                extra={
                    "structured": {
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code,
                        "duration_ms": elapsed_ms,
                    }
                },
            )
            return response
        finally:
            reset_request_id(token)

    register_exception_handlers(app)

    app.include_router(health_router)
    app.include_router(targets_router)
    app.include_router(lightcurves_router)
    app.include_router(detection_router)
    app.include_router(ml_router)

    app.include_router(acquisition_router)
    app.include_router(preprocessing_router)

    return app


app = create_app()
