"""Domain exceptions for EXO-SCAN NASA astronomical data acquisition."""

from __future__ import annotations


class ExoScanAcquisitionError(Exception):
    """Base error for astronomical data acquisition operations."""


class InvalidIdentifierError(ExoScanAcquisitionError):
    """Raised when a user-supplied target identifier is empty or contains unsafe characters."""


class TargetNotFoundError(ExoScanAcquisitionError):
    """Raised when an astronomical target cannot be resolved in NASA catalogs."""


class ArchiveNetworkError(ExoScanAcquisitionError):
    """Raised when NASA MAST or Exoplanet Archive TAP fails after retries."""


class ArchiveTimeoutError(ArchiveNetworkError):
    """Raised when contacting NASA MAST or Exoplanet Archive TAP exceeds the request timeout."""


class ObservationUnavailableError(ExoScanAcquisitionError):
    """Raised when no matching observations or downloadable FITS products are available."""


class FileSizeLimitExceededError(ExoScanAcquisitionError):
    """Raised when a remote observation exceeds the configured max_file_size_mb guard."""


class DataValidationError(ExoScanAcquisitionError):
    """Raised when downloaded FITS or JSON data fails integrity or schema validation."""
