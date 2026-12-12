"""NASA Exoplanet Archive KOI & TESS TOI labeling policies and anti-leakage feature selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

TABULAR_PHYSICAL_FEATURES: tuple[str, ...] = (
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_model_snr",
    "koi_impact",
    "koi_ror",
    "koi_dor",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "koi_kepmag",
)

# Strictly observable via blind BLS photometry + basic host star catalog (no MCMC impact/Kepler mag)
BLS_PHOTOMETRIC_FEATURES: tuple[str, ...] = (
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_ror",
    "koi_dor",
    "duty_cycle",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
)

EXCLUDED_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "koi_disposition",
    "koi_pdisposition",
    "koi_score",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
)

LABELING_POLICY = {
    "source_table": "NASA Exoplanet Archive Q1-Q17 DR25+ Cumulative KOI Table",
    "positive_label": {"value": 1, "koi_disposition": "CONFIRMED"},
    "negative_label": {"value": 0, "koi_disposition": "FALSE POSITIVE"},
    "excluded_dispositions": ["CANDIDATE"],
    "leakage_exclusions": list(EXCLUDED_LEAKAGE_COLUMNS),
    "calibration_disclaimer": (
        "Model outputs are conditioned on the labeled KOI cohort (CONFIRMED vs FALSE POSITIVE). "
        "Even after validation-split sigmoid recalibration, outputs represent cohort triage scores "
        "rather than confirmed planet probabilities or astrophysical validation."
    ),
}

TESS_LABELING_POLICY = {
    "source_table": "NASA Exoplanet Archive TESS Objects of Interest (toi)",
    "positive_dispositions": ["CP", "KP"],
    "negative_dispositions": ["FP", "FA"],
    "excluded_dispositions": ["PC", "APC"],
    "domain_notes": (
        "TESS observations differ systematically from Kepler in baseline (~27.4d sectors vs ~4yr), "
        "cadence (2-min/10-min/30-min vs 29.4-min), pixel scale (21 arcsec/px vs 4 arcsec/px, higher blend rate), "
        "and brighter/redder target selection."
    ),
}


@dataclass(slots=True)
class KoiRecord:
    """Single Kepler Object of Interest (KOI) record with binary label and physical observables."""

    kepoi_name: str
    kepid: int
    koi_disposition: str
    label: int
    koi_period: float
    koi_time0bk: float
    koi_duration: float
    koi_depth: float
    koi_model_snr: float
    koi_impact: float | None
    koi_ror: float | None
    koi_dor: float | None
    koi_steff: float | None
    koi_slogg: float | None
    koi_srad: float | None
    koi_kepmag: float | None
    ra_deg: float | None = None
    dec_deg: float | None = None

    @property
    def duty_cycle(self) -> float | None:
        if self.koi_period <= 0 or self.koi_duration <= 0:
            return None
        return (self.koi_duration / 24.0) / self.koi_period

    def to_feature_dict(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in TABULAR_PHYSICAL_FEATURES}

    def to_bls_feature_dict(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in BLS_PHOTOMETRIC_FEATURES}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def map_koi_disposition_to_label(disposition: str | None) -> int | None:
    """Map NASA KOI disposition under the documented labeling policy.

    Returns:
        1 for CONFIRMED, 0 for FALSE POSITIVE, None for CANDIDATE or unknown.
    """
    if not disposition:
        return None
    norm = disposition.strip().upper()
    if norm == "CONFIRMED":
        return 1
    if norm == "FALSE POSITIVE":
        return 0
    return None


def map_toi_disposition_to_label(disposition: str | None) -> int | None:
    """Map TESS TFOPWG disposition cleanly without treating PC/APC candidates as ground truth."""
    if not disposition:
        return None
    norm = disposition.strip().upper()
    if norm in {"CP", "KP"}:
        return 1
    if norm in {"FP", "FA"}:
        return 0
    return None
