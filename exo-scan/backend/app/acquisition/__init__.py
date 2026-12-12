"""NASA Astronomical Data Acquisition Module for EXO-SCAN."""

from app.acquisition.exceptions import (
    ArchiveNetworkError,
    DataValidationError,
    ExoScanAcquisitionError,
    FileSizeLimitExceededError,
    InvalidIdentifierError,
    ObservationUnavailableError,
    TargetNotFoundError,
)
from app.acquisition.fits_parser import parse_lightcurve_fits
from app.acquisition.models import (
    NASA_LICENSING_ATTRIBUTION,
    CadenceType,
    DownloadedObservation,
    LightCurveData,
    MissionType,
    ObservationSummary,
    PlanetSummary,
    ProductFile,
    ProvenanceRecord,
    TargetResolution,
)
from app.acquisition.service import NasaDataAcquisitionService

__all__ = [
    "ArchiveNetworkError",
    "CadenceType",
    "DataValidationError",
    "DownloadedObservation",
    "ExoScanAcquisitionError",
    "FileSizeLimitExceededError",
    "InvalidIdentifierError",
    "LightCurveData",
    "MissionType",
    "NASA_LICENSING_ATTRIBUTION",
    "NasaDataAcquisitionService",
    "ObservationSummary",
    "ObservationUnavailableError",
    "PlanetSummary",
    "ProductFile",
    "ProvenanceRecord",
    "TargetNotFoundError",
    "TargetResolution",
    "parse_lightcurve_fits",
]
