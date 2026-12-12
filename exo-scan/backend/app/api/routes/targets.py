"""FastAPI endpoints for astronomical target search, target profiles, and KOI candidates."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, Path, Query

from app.schemas.common import ErrorResponse
from app.schemas.targets import (
    CandidatesResponse,
    TargetDetailResponse,
    TargetSearchResponse,
)
from app.services.target_service import get_target_profile, list_candidates, search_targets

router = APIRouter(prefix="/api", tags=["targets & candidates"])


@router.get(
    "/targets/search",
    response_model=TargetSearchResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Search Kepler/MAST astronomical targets",
    description="Searches official NASA Exoplanet Archive TAP catalogs (keplernames, pscomppars, cumulative KOI) and seed targets without blocking.",
)
async def api_search_targets(
    q: str = Query(..., min_length=2, max_length=64, description="Target name, KIC ID, or KOI prefix (e.g. 'Kepler-10', 'KIC 11904151', 'K00072')."),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict[str, object]:
    return await asyncio.to_thread(search_targets, q, limit=limit)


@router.get(
    "/targets/{target_id}",
    response_model=TargetDetailResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
    summary="Get complete target dossier",
    description="Resolves canonical stellar/planet properties, cumulative KOI parameters (excluding leakage flags), and selective MAST light-curve products.",
)
async def api_get_target(
    target_id: str = Path(..., min_length=2, max_length=64),
    include_products: bool = Query(default=True),
) -> dict[str, object]:
    return await asyncio.to_thread(get_target_profile, target_id, include_products=include_products)


@router.get(
    "/candidates",
    response_model=CandidatesResponse,
    responses={400: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
    summary="List KOI transit candidates and vetted catalog entries",
    description="Queries NASA Exoplanet Archive cumulative KOI table with filtering by disposition, minimum SNR, and maximum orbital period.",
)
async def api_list_candidates(
    disposition: Literal["ALL", "CANDIDATE", "CONFIRMED", "FALSE POSITIVE"] = Query(default="ALL"),
    min_snr: float | None = Query(default=None, ge=0.0, le=100000.0),
    max_period: float | None = Query(default=None, gt=0.0, le=5000.0),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=10000),
) -> dict[str, object]:
    return await asyncio.to_thread(
        list_candidates,
        disposition=disposition,
        min_snr=min_snr,
        max_period=max_period,
        limit=limit,
        offset=offset,
    )
