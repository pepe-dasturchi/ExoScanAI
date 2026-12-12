"""Pydantic v2 schemas for ML model registry, inference predictions, and experiment reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelArtifactSummary(BaseModel):
    model_name: str
    display_name: str
    run_id: str
    backend: str
    artifact_path: str
    artifact_size_bytes: int
    ready_for_inference: bool
    input_representation: str | None = None
    selected_hyperparameters: dict[str, Any] = Field(default_factory=dict)
    validation_pr_auc: float | None = None
    operating_threshold: float | None = None
    test_metrics_summary: dict[str, Any] = Field(default_factory=dict)


class ModelsListResponse(BaseModel):
    run_id: str
    count: int
    calibration_disclaimer: str
    models: list[ModelArtifactSummary]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_name": "random_forest",
                "run_id": "latest",
                "kepoi_name": "K00072.01",
            }
        }
    )

    model_name: Literal["logistic_regression", "random_forest", "xgboost", "cnn_1d"] = "random_forest"
    run_id: str = Field(default="latest", pattern=r"^[A-Za-z0-9_-]{1,32}$")
    target_id: str | None = Field(default=None, min_length=2, max_length=64)
    kepoi_name: str | None = Field(default=None, pattern=r"^K\d{5}\.\d{2}$")
    features: dict[str, float | None] | None = None
    lightcurve_channels: list[list[float]] | None = None
    feature_track: Literal["auto", "catalog", "bls_photometric"] = "auto"
    mission_hint: str | None = Field(default=None, max_length=16)

    @model_validator(mode="after")
    def validate_input_source(self) -> PredictionRequest:
        if not any([self.target_id, self.kepoi_name, self.features, self.lightcurve_channels]):
            raise ValueError(
                "Provide at least one of 'target_id', 'kepoi_name', 'features', or 'lightcurve_channels'."
            )
        if self.lightcurve_channels is not None and len(self.lightcurve_channels) != 3:
            raise ValueError("'lightcurve_channels' must contain exactly 3 channels [global, local, odd_even].")
        return self


class PredictionUncertainty(BaseModel):
    decision_margin: float = Field(..., ge=0.0, le=1.0)
    binary_entropy_bits: float = Field(..., ge=0.0, le=1.0)
    confidence_tier: Literal["high", "moderate", "low"]
    imputed_feature_count: int = 0
    imputed_features: list[str] = Field(default_factory=list)
    feature_completeness: float = Field(default=1.0, ge=0.0, le=1.0)
    ensemble_score_std: float | None = None
    ensemble_ci95: list[float] | None = None
    ensemble_agreement: float | None = None
    n_estimators: int | None = None
    platt_recalibrated_score: float | None = None
    preprocessing_parity_verified: bool = True
    model_test_calibration: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    model_name: str
    run_id: str
    backend: str
    target_identifier: str | None = None
    kepoi_name: str | None = None
    ranking_score: float = Field(..., ge=0.0, le=1.0)
    operating_threshold: float = Field(..., ge=0.0, le=1.0)
    predicted_label: Literal["CONFIRMED_LIKE_SIGNAL", "FALSE_POSITIVE_LIKE"]
    predicted_class: int = Field(..., ge=0, le=1)
    is_calibrated_probability: bool = False
    calibration_disclaimer: str
    input_source: str
    features_used: dict[str, float | None] = Field(default_factory=dict)
    artifact_path: str
    uncertainty: PredictionUncertainty


class ExperimentsResponse(BaseModel):
    available_runs: list[str]
    selected_run_id: str
    report: dict[str, Any]
