"""Typed data models for target resolution, observation metadata, provenance, and light curves."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class MissionType(str, Enum):
    """Supported NASA space photometry missions."""

    KEPLER = "Kepler"
    K2 = "K2"
    TESS = "TESS"


class CadenceType(str, Enum):
    """Light curve cadence classifications."""

    LONG = "long"
    SHORT = "short"
    ANY = "any"


NASA_LICENSING_ATTRIBUTION = {
    "policy": "NASA Open Data / Public Domain (17 U.S.C. § 105)",
    "mast_acknowledgment": (
        "Data presented in this repository were obtained from the Mikulski Archive for Space "
        "Telescopes (MAST) at the Space Telescope Science Institute (STScI). STScI is operated "
        "by the Association of Universities for Research in Astronomy, Inc., under NASA contract "
        "NAS5-26555."
    ),
    "exoplanet_archive_acknowledgment": (
        "Target and planetary metadata were retrieved from the NASA Exoplanet Archive, operated "
        "by the California Institute of Technology, under contract with the National Aeronautics "
        "and Space Administration under the Exoplanet Exploration Program."
    ),
    "kepler_doi": "10.17909/T9488N",
    "tess_doi": "10.17909/t9-nmc8-f686",
    "exoplanet_archive_doi": "10.26133/NEA12",
}


@dataclass(slots=True)
class PlanetSummary:
    """Published exoplanet parameters from NASA Exoplanet Archive TAP."""

    pl_name: str
    hostname: str
    pl_orbper_days: float | None = None
    pl_rade_earth: float | None = None
    pl_bmasse_earth: float | None = None
    pl_eqt_k: float | None = None
    disc_year: int | None = None
    disc_facility: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TargetResolution:
    """Resolved astronomical target identifiers and stellar parameters."""

    query_identifier: str
    canonical_name: str
    kic_id: int | None = None
    tic_id: int | None = None
    mast_target_name: str | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    stellar_teff_k: float | None = None
    stellar_radius_solar: float | None = None
    stellar_mass_solar: float | None = None
    stellar_logg: float | None = None
    distance_pc: float | None = None
    resolver_source: str = "NASA Exoplanet Archive + MAST"
    planets: list[PlanetSummary] = field(default_factory=list)

    @property
    def target_slug(self) -> str:
        raw = f"kic_{self.kic_id}" if self.kic_id else self.canonical_name.lower()
        return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw).strip("_")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["target_slug"] = self.target_slug
        return data


@dataclass(slots=True)
class ObservationSummary:
    """Available mission observation returned by MAST CAOM or Lightkurve."""

    obsid: int
    obs_id: str
    mission: str
    target_name: str
    t_min_mjd: float | None
    t_max_mjd: float | None
    t_exptime_sec: float | None
    cadence_type: str
    dataproduct_type: str
    provenance_name: str
    project: str
    instrument_name: str
    data_url: str | None = None
    quarter_or_sector: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProductFile:
    """Downloadable individual science product (e.g., single-quarter _llc.fits)."""

    obsid: int
    obs_id: str
    mission: str
    filename: str
    data_uri: str
    download_url: str
    size_bytes: int
    description: str
    cadence_type: str
    quarter_or_sector: int | None = None
    t_min_mjd: float | None = None
    t_max_mjd: float | None = None
    t_exptime_sec: float | None = None
    provenance_name: str = "Kepler"
    project: str = "Kepler"
    instrument_name: str = "Kepler"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProvenanceRecord:
    """Full scientific provenance saved alongside each raw FITS file."""

    schema_version: str
    query_identifier: str
    canonical_name: str
    kic_id: int | None
    tic_id: int | None
    mast_target_name: str | None
    ra_deg: float | None
    dec_deg: float | None
    mission: str
    obsid: int
    obs_id: str
    filename: str
    cadence_type: str
    quarter_or_sector: int | None
    t_min_mjd: float | None
    t_max_mjd: float | None
    t_exptime_sec: float | None
    date_obs_utc: str | None
    date_end_utc: str | None
    bjd_ref: float | None
    total_cadences: int
    valid_cadences: int
    missing_cadences: int
    archive_source: str
    provenance_name: str
    project: str
    instrument_name: str
    mast_uri: str
    source_url: str
    local_fits_path: str
    sha256: str
    file_size_bytes: int
    downloaded_at_utc: str
    cache_hit: bool
    parser_engine: str
    fits_headers: dict[str, Any] = field(default_factory=dict)
    licensing_and_attribution: dict[str, Any] = field(
        default_factory=lambda: dict(NASA_LICENSING_ATTRIBUTION)
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DownloadedObservation:
    """Result record for a single downloaded or cached observation product."""

    filename: str
    local_fits_path: str
    provenance_path: str
    cache_hit: bool
    provenance: ProvenanceRecord

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "local_fits_path": self.local_fits_path,
            "provenance_path": self.provenance_path,
            "cache_hit": self.cache_hit,
            "provenance": self.provenance.to_dict(),
        }


@dataclass(slots=True)
class LightCurveData:
    """Parsed photometry arrays and header metadata from a Kepler/TESS FITS file."""

    filename: str
    mission: str
    target_name: str
    kic_id: int | None
    quarter_or_sector: int | None
    bjd_ref: float | None
    date_obs_utc: str | None
    date_end_utc: str | None
    flux_unit: str
    time_unit: str
    parser_engine: str
    total_cadences: int
    valid_cadences: int
    missing_cadences: int
    time: list[float]
    pdcsap_flux: list[float | None]
    pdcsap_flux_err: list[float | None]
    sap_flux: list[float | None]
    quality: list[int]
    primary_headers: dict[str, Any] = field(default_factory=dict)
    lightcurve_headers: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
