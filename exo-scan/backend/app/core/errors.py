"""Consistent structured error responses and FastAPI exception handlers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.acquisition.exceptions import (
    ArchiveNetworkError,
    ArchiveTimeoutError,
    DataValidationError,
    ExoScanAcquisitionError,
    FileSizeLimitExceededError,
    InvalidIdentifierError,
    ObservationUnavailableError,
    TargetNotFoundError,
)
from app.core.logging import get_logger, get_request_id

logger = get_logger("errors")


@dataclass(slots=True)
class ApiDomainError(Exception):
    """Consistent application error decoupled from HTTP framework."""

    status_code: int
    code: str
    message: str
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        return self.message


def build_error_payload(
    *,
    code: str,
    message: str,
    status_code: int,
    details: Any | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "status_code": status_code,
            "request_id": get_request_id(),
            "details": details,
        }
    }


def map_acquisition_error(exc: ExoScanAcquisitionError) -> ApiDomainError:
    if isinstance(exc, InvalidIdentifierError):
        return ApiDomainError(400, "INVALID_TARGET_IDENTIFIER", str(exc))
    if isinstance(exc, TargetNotFoundError):
        return ApiDomainError(404, "TARGET_NOT_FOUND", str(exc))
    if isinstance(exc, ObservationUnavailableError):
        return ApiDomainError(404, "OBSERVATION_UNAVAILABLE", str(exc))
    if isinstance(exc, FileSizeLimitExceededError):
        return ApiDomainError(413, "PAYLOAD_SIZE_EXCEEDED", str(exc))
    if isinstance(exc, DataValidationError):
        return ApiDomainError(422, "SCIENTIFIC_DATA_INVALID", str(exc))
    if isinstance(exc, ArchiveTimeoutError):
        return ApiDomainError(504, "NASA_ARCHIVE_TIMEOUT", str(exc))
    if isinstance(exc, ArchiveNetworkError):
        return ApiDomainError(502, "NASA_ARCHIVE_UNAVAILABLE", str(exc))
    return ApiDomainError(500, "ACQUISITION_INTERNAL_ERROR", str(exc))


def register_exception_handlers(app: Any) -> None:
    """Attach consistent JSON error handlers to a FastAPI app instance."""
    from fastapi import HTTPException, Request
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    @app.exception_handler(ApiDomainError)
    async def handle_domain_error(_request: Request, exc: ApiDomainError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=exc.code,
                message=exc.message,
                status_code=exc.status_code,
                details=jsonable_encoder(exc.details),
            ),
        )

    @app.exception_handler(ExoScanAcquisitionError)
    async def handle_acq_error(_request: Request, exc: ExoScanAcquisitionError) -> JSONResponse:
        mapped = map_acquisition_error(exc)
        return JSONResponse(
            status_code=mapped.status_code,
            content=build_error_payload(
                code=mapped.code,
                message=mapped.message,
                status_code=mapped.status_code,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=build_error_payload(
                code="VALIDATION_ERROR",
                message="Request validation failed.",
                status_code=422,
                details=jsonable_encoder(exc.errors()),
            ),
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
        code = f"HTTP_{exc.status_code}"
        detail_msg = exc.detail if isinstance(exc.detail, str) else "Request failed"
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=code,
                message=detail_msg,
                status_code=exc.status_code,
                details=None if isinstance(exc.detail, str) else exc.detail,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend exception", extra={"structured": {"error_type": type(exc).__name__}})
        return JSONResponse(
            status_code=500,
            content=build_error_payload(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal server error occurred.",
                status_code=500,
            ),
        )
