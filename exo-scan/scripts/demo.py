"""Self-contained technical demonstration of the EXO-SCAN pipeline and inference cache."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TESTS_DIR = REPO_ROOT
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from app.config import Settings
from app.core.cache import get_api_cache
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig
from app.services.ml_inference_service import predict_transit, warmup_models
from ml.preprocessing.cnn_representations import (
    CANONICAL_CNN_PREPROCESSING_SPEC,
    build_cnn_lightcurve_views,
)


def _run_offline_demo() -> dict[str, object]:
    from tests.unit.test_fastapi_backend import _make_sample_fits_bytes

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_data = Path(tmpdir) / "data"
        raw_target_dir = tmp_data / "raw" / "kepler" / "kic_11904151"
        raw_target_dir.mkdir(parents=True, exist_ok=True)
        fits_path = raw_target_dir / "kplr011904151-demo_llc.fits"
        fits_bytes = _make_sample_fits_bytes(period_days=3.5, depth_frac=0.012)
        fits_path.write_bytes(fits_bytes)

        orig_from_env = Settings.from_env

        def _demo_settings(cls=Settings):
            s = orig_from_env()
            s.repo_root = REPO_ROOT
            s.data_dir = tmp_data
            s.raw_dir = tmp_data / "raw"
            s.processed_dir = tmp_data / "processed"
            return s

        with patch("app.config.Settings.from_env", side_effect=_demo_settings):
            t0 = time.perf_counter()
            prep_cfg = PreprocessingConfig(
                flux_channel=CANONICAL_CNN_PREPROCESSING_SPEC["flux_channel"],
                quality_mask_mode=CANONICAL_CNN_PREPROCESSING_SPEC["quality_mask_mode"],
                normalization_mode=CANONICAL_CNN_PREPROCESSING_SPEC["normalization_mode"],
                sigma_upper=float(CANONICAL_CNN_PREPROCESSING_SPEC["sigma_upper"]),
                sigma_lower=float(CANONICAL_CNN_PREPROCESSING_SPEC["sigma_lower"]),
                protect_coherent_dips=bool(CANONICAL_CNN_PREPROCESSING_SPEC["protect_coherent_dips"]),
                detrend_method=CANONICAL_CNN_PREPROCESSING_SPEC["detrend_method"],
                detrend_window_cadences=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_window_cadences"]),
                detrend_polyorder=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_polyorder"]),
                detrend_iterations=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_iterations"]),
                period_days=None,
                run_bls_search=True,
                bls_min_period_days=1.5,
                bls_max_period_days=6.0,
            )
            prep = PhotometricPreprocessor().run_on_fits(
                fits_path, config=prep_cfg, save_outputs=False
            )
            ti = prep.transit_inspection
            assert ti is not None
            prep_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            cnn_views = build_cnn_lightcurve_views(
                time=prep.processed_time,
                detrended_flux=prep.processed_flux,
                period_days=ti.period_days,
                epoch_bkjd=ti.epoch_bjd,
                duration_hours=ti.duration_hours,
                view_length=int(CANONICAL_CNN_PREPROCESSING_SPEC["view_length"]),
            )

            sample_features = {
                "koi_period": ti.period_days,
                "koi_duration": ti.duration_hours,
                "koi_depth": ti.depth_ppm,
                "koi_model_snr": ti.snr,
                "koi_impact": None,
                "koi_ror": round((max(0.0, ti.depth_ppm) / 1e6) ** 0.5, 6),
                "koi_dor": None,
                "koi_steff": 5708.0,
                "koi_slogg": 4.35,
                "koi_srad": 1.065,
                "koi_kepmag": 10.96,
            }

            cache = get_api_cache()
            cache.invalidate()

            t_cold_rf_0 = time.perf_counter()
            rf_cold = predict_transit(
                model_name="random_forest",
                run_id="latest",
                features=sample_features,
            )
            cold_rf_ms = round((time.perf_counter() - t_cold_rf_0) * 1000.0, 3)

            cache.invalidate()
            t_cold_cnn_0 = time.perf_counter()
            cnn_cold = predict_transit(
                model_name="cnn_1d",
                run_id="latest",
                lightcurve_channels=cnn_views,
            )
            cold_cnn_ms = round((time.perf_counter() - t_cold_cnn_0) * 1000.0, 3)

            cache.invalidate()
            t_warm_0 = time.perf_counter()
            warmed = warmup_models("latest")
            warmup_ms = round((time.perf_counter() - t_warm_0) * 1000.0, 3)

            rf_warm_latencies: list[float] = []
            cnn_warm_latencies: list[float] = []
            for _ in range(10):
                t_a = time.perf_counter()
                rf_warm = predict_transit(
                    model_name="random_forest",
                    run_id="latest",
                    features=sample_features,
                )
                rf_warm_latencies.append((time.perf_counter() - t_a) * 1000.0)

                t_b = time.perf_counter()
                cnn_warm = predict_transit(
                    model_name="cnn_1d",
                    run_id="latest",
                    lightcurve_channels=cnn_views,
                )
                cnn_warm_latencies.append((time.perf_counter() - t_b) * 1000.0)

            rf_warm_mean_ms = round(sum(rf_warm_latencies) / len(rf_warm_latencies), 3)
            cnn_warm_mean_ms = round(sum(cnn_warm_latencies) / len(cnn_warm_latencies), 3)

            return {
                "mode": "offline_synthetic_fits_plus_real_latest_artifacts",
                "target": "Kepler-10 (KIC 11904151 benchmark fixture)",
                "preprocessing_bls_ms": prep_ms,
                "noise_metrics": {
                    "raw_cdpp_6_5hr_ppm": prep.noise_metrics.raw_cdpp_6_5hr_ppm,
                    "processed_cdpp_6_5hr_ppm": prep.noise_metrics.processed_cdpp_6_5hr_ppm,
                    "retention_percent": prep.noise_metrics.retention_percent,
                },
                "bls_detection": {
                    "method": ti.method,
                    "period_days": ti.period_days,
                    "depth_ppm": ti.depth_ppm,
                    "snr": ti.snr,
                    "signal_detected": ti.signal_detected,
                },
                "ml_predictions": {
                    "random_forest": {
                        "ranking_score": rf_warm["ranking_score"],
                        "operating_threshold": rf_warm["operating_threshold"],
                        "predicted_label": rf_warm["predicted_label"],
                        "confidence_tier": rf_warm["uncertainty"]["confidence_tier"],
                        "ensemble_ci95": rf_warm["uncertainty"]["ensemble_ci95"],
                        "is_calibrated_probability": rf_warm["is_calibrated_probability"],
                        "cold_warm_parity": rf_cold["ranking_score"] == rf_warm["ranking_score"],
                    },
                    "cnn_1d": {
                        "ranking_score": cnn_warm["ranking_score"],
                        "operating_threshold": cnn_warm["operating_threshold"],
                        "predicted_label": cnn_warm["predicted_label"],
                        "confidence_tier": cnn_warm["uncertainty"]["confidence_tier"],
                        "is_calibrated_probability": cnn_warm["is_calibrated_probability"],
                        "cold_warm_parity": cnn_cold["ranking_score"] == cnn_warm["ranking_score"],
                    },
                },
                "inference_benchmark": {
                    "warmed_models": warmed,
                    "startup_warmup_ms": warmup_ms,
                    "rf_cold_ms": cold_rf_ms,
                    "rf_warm_mean_ms": rf_warm_mean_ms,
                    "rf_speedup_x": round(cold_rf_ms / max(rf_warm_mean_ms, 0.001), 2),
                    "cnn_cold_ms": cold_cnn_ms,
                    "cnn_warm_mean_ms": cnn_warm_mean_ms,
                    "cnn_speedup_x": round(cold_cnn_ms / max(cnn_warm_mean_ms, 0.001), 2),
                },
            }


def _run_live_demo(target: str) -> dict[str, object]:
    from app.services.detection_service import run_detection_analysis

    stages: list[tuple[str, int, str]] = []
    t0 = time.perf_counter()
    warmup_models("latest")
    res = run_detection_analysis(
        target,
        ml_model_name="random_forest",
        ml_run_id="latest",
        save_outputs=False,
        stage_cb=lambda st, pct, det: stages.append((st, pct, det)),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "mode": "live_nasa_mast_tap",
        "target": res["target"]["canonical_name"],
        "kic_id": res["target"]["kic_id"],
        "elapsed_ms": elapsed_ms,
        "stages": stages,
        "transit_inspection": res["preprocessing"]["transit_inspection"],
        "ml_classification": res["ml_classification"],
    }


def main() -> int:
    live = os.getenv("DEMO_LIVE") == "1"
    target = os.getenv("DEMO_TARGET", "Kepler-10")
    output = _run_live_demo(target) if live else _run_offline_demo()
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
