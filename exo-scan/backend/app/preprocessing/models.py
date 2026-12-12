"""Typed configuration, audit logs, and scientific output models for photometric preprocessing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

FluxChannel = Literal["pdcsap", "sap"]
QualityMaskMode = Literal["default", "hard", "hardest", "none"]
NormalizationMode = Literal["median", "mean", "ppm"]
DetrendMethod = Literal["savgol", "running_median", "none"]


@dataclass(slots=True)
class PreprocessingConfig:
    """Reproducible configuration for the photometric preprocessing pipeline."""

    flux_channel: FluxChannel = "pdcsap"
    quality_mask_mode: QualityMaskMode = "default"
    normalization_mode: NormalizationMode = "median"
    sigma_upper: float = 4.5
    sigma_lower: float | None = 8.0
    protect_coherent_dips: bool = True
    detrend_method: DetrendMethod = "savgol"
    detrend_window_cadences: int = 101
    detrend_window_hours: float | None = None
    detrend_polyorder: int = 2
    detrend_iterations: int = 3
    detrend_mask_sigma: float = 2.5
    gap_threshold_days: float = 0.5
    period_days: float | None = None
    epoch_bjd: float | None = None
    transit_duration_hours: float | None = None
    phase_bins: int = 120
    run_bls_search: bool = True
    bls_min_period_days: float = 0.4
    bls_max_period_days: float = 15.0

    def config_hash(self) -> str:
        serialized = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["config_hash"] = self.config_hash()
        return data


@dataclass(slots=True)
class PreprocessingStepLog:
    """Immutable audit record for one deterministic preprocessing operation."""

    step_index: int
    operation: str
    engine: str
    parameters: dict[str, Any]
    input_count: int
    output_count: int
    flagged_or_excluded: int
    notes: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class QualityFilterReport:
    """Breakdown of missing values and Kepler/TESS quality flag exclusions."""

    total_raw_cadences: int
    missing_time_count: int
    missing_flux_count: int
    nonpositive_flux_count: int
    nonmonotonic_time_count: int
    quality_flagged_count: int
    valid_retained_count: int
    bitmask_histogram: dict[str, int]
    excluded_samples_preview: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class OutlierReport:
    """Summary of asymmetric sigma-clipping outlier detection."""

    evaluated_count: int
    upper_outliers_flagged: int
    lower_outliers_flagged: int
    coherent_dips_protected: int
    retained_after_outliers: int
    flagged_points: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class NoiseQualityMetrics:
    """Before-and-after photometric precision and gap metrics."""

    raw_median_flux: float
    raw_rms_ppm: float
    raw_mad_ppm: float
    raw_cdpp_6_5hr_ppm: float
    processed_rms_ppm: float
    processed_mad_ppm: float
    processed_cdpp_6_5hr_ppm: float
    noise_improvement_factor: float
    retention_percent: float
    time_span_days: float
    num_data_gaps: int
    max_gap_days: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PhaseFoldedResult:
    """Phase-folded and binned light curve arrays."""

    period_days: float
    epoch_bjd: float
    phase: list[float]
    flux: list[float]
    bin_centers: list[float]
    bin_median_flux: list[float]
    bin_std_err: list[float]
    bin_counts: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TransitInspectionResult:
    """Transit signal characterization and odd/even diagnostic check."""

    method: str
    period_days: float
    epoch_bjd: float
    duration_hours: float
    depth_ppm: float
    depth_percent: float
    snr: float
    in_transit_cadences: int
    out_of_transit_cadences: int
    odd_depth_ppm: float | None
    even_depth_ppm: float | None
    odd_even_diff_sigma: float | None
    secondary_depth_ppm: float | None
    signal_detected: bool
    assessment_notes: list[str] = field(default_factory=list)
    bls_periodogram: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PreprocessingResult:
    """Complete reproducible output containing raw comparison, processed series, and audit manifest."""

    schema_version: str
    source_fits_path: str
    source_filename: str
    raw_source_sha256: str
    target_name: str
    kic_id: int | None
    mission: str
    quarter_or_sector: int | None
    bjd_ref: float | None
    processed_at_utc: str
    reproduce_command: str
    config: PreprocessingConfig
    step_logs: list[PreprocessingStepLog]
    quality_report: QualityFilterReport
    outlier_report: OutlierReport
    noise_metrics: NoiseQualityMetrics
    raw_time: list[float]
    raw_normalized_flux: list[float | None]
    raw_status: list[str]
    processed_time: list[float]
    processed_flux: list[float]
    processed_flux_err: list[float | None]
    pre_detrend_flux: list[float]
    trend_model: list[float]
    phase_folded: PhaseFoldedResult | None = None
    transit_inspection: TransitInspectionResult | None = None
    processed_data_path: str | None = None
    manifest_path: str | None = None

    def to_dict(self, *, max_points: int | None = None) -> dict[str, Any]:
        def _ds(arr: list[Any]) -> list[Any]:
            if max_points is None or len(arr) <= max_points or max_points <= 0:
                return arr
            step = max(1, len(arr) // max_points)
            return arr[::step]

        return {
            "schema_version": self.schema_version,
            "source_fits_path": self.source_fits_path,
            "source_filename": self.source_filename,
            "raw_source_sha256": self.raw_source_sha256,
            "target_name": self.target_name,
            "kic_id": self.kic_id,
            "mission": self.mission,
            "quarter_or_sector": self.quarter_or_sector,
            "bjd_ref": self.bjd_ref,
            "processed_at_utc": self.processed_at_utc,
            "reproduce_command": self.reproduce_command,
            "config": self.config.to_dict(),
            "step_logs": [s.to_dict() for s in self.step_logs],
            "quality_report": self.quality_report.to_dict(),
            "outlier_report": self.outlier_report.to_dict(),
            "noise_metrics": self.noise_metrics.to_dict(),
            "raw_time": _ds(self.raw_time),
            "raw_normalized_flux": _ds(self.raw_normalized_flux),
            "raw_status": _ds(self.raw_status),
            "processed_time": _ds(self.processed_time),
            "processed_flux": _ds(self.processed_flux),
            "processed_flux_err": _ds(self.processed_flux_err),
            "pre_detrend_flux": _ds(self.pre_detrend_flux),
            "trend_model": _ds(self.trend_model),
            "phase_folded": (
                {
                    **self.phase_folded.to_dict(),
                    "phase": _ds(self.phase_folded.phase),
                    "flux": _ds(self.phase_folded.flux),
                }
                if self.phase_folded
                else None
            ),
            "transit_inspection": (
                self.transit_inspection.to_dict() if self.transit_inspection else None
            ),
            "processed_data_path": self.processed_data_path,
            "manifest_path": self.manifest_path,
        }
