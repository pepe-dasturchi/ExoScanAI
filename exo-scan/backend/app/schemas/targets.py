"""Pydantic v2 schemas for target search, target dossiers, and KOI candidates."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TargetSearchHit(BaseModel):
    canonical_name: str
    kic_id: int | None = None
    kepoi_names: list[str] = Field(default_factory=list)
    koi_dispositions: list[str] = Field(default_factory=list)
    planet_count: int = 0
    stellar_teff_k: float | None = None
    stellar_radius_solar: float | None = None
    source: str


class TargetSearchResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "Kepler-10",
                "count": 1,
                "cached": False,
                "results": [
                    {
                        "canonical_name": "Kepler-10",
                        "kic_id": 11904151,
                        "kepoi_names": ["K00072.01", "K00072.02"],
                        "koi_dispositions": ["CONFIRMED"],
                        "planet_count": 3,
                        "stellar_teff_k": 5708.0,
                        "stellar_radius_solar": 1.065,
                        "source": "nasa_exoplanet_archive_tap",
                    }
                ],
            }
        }
    )

    query: str
    count: int
    cached: bool
    results: list[TargetSearchHit]


class KoiCatalogEntry(BaseModel):
    kepoi_name: str
    kepid: int
    koi_disposition: str
    koi_period: float | None = None
    koi_time0bk: float | None = None
    koi_duration: float | None = None
    koi_depth: float | None = None
    koi_model_snr: float | None = None
    koi_impact: float | None = None
    koi_ror: float | None = None
    koi_dor: float | None = None
    koi_steff: float | None = None
    koi_slogg: float | None = None
    koi_srad: float | None = None
    koi_kepmag: float | None = None


class TargetDetailResponse(BaseModel):
    target: dict[str, Any]
    koi_entries: list[KoiCatalogEntry] = Field(default_factory=list)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    products: list[dict[str, Any]] = Field(default_factory=list)
    observations_error: str | None = None
    cached: bool = False


class CandidatesResponse(BaseModel):
    disposition_filter: Literal["ALL", "CANDIDATE", "CONFIRMED", "FALSE POSITIVE"]
    total_returned: int
    limit: int
    offset: int
    cached: bool
    candidates: list[KoiCatalogEntry]
