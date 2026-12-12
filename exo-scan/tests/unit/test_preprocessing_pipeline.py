"""Automated unit tests for the 9-stage EXO-SCAN photometric preprocessing pipeline."""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from app.acquisition.models import LightCurveData
from app.config import Settings
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig


def make_example_kepler_lightcurve(
    *,
    num_cadences: int = 800,
    period_days: float = 2.4,
    epoch_bjd: float = 132.2,
    transit_depth: float = 0.004,
    duration_days: float = 0.12,
) -> LightCurveData:
    """Create a deterministic Kepler-like light curve with stellar drift, gap, flags, flare, and transits."""
    rng = random.Random(42)
    dt = 0.020434
    time: list[float] = []
    pdcsap: list[float | None] = []
    pdcsap_err: list[float | None] = []
    sap: list[float | None] = []
    quality: list[int] = []

    base_flux = 100000.0
    for i in range(num_cadences):
        t = 131.5 + i * dt + (1.2 if i >= 400 else 0.0)
        stellar_trend = 1.0 + 0.0035 * math.sin(2.0 * math.pi * (t - 131.5) / 5.5)

        phase = ((t - epoch_bjd + 0.5 * period_days) % period_days) / period_days - 0.5
        in_transit = abs(phase * period_days) <= (duration_days / 2.0)
        transit_factor = (1.0 - transit_depth) if in_transit else 1.0

        noise = rng.gauss(0.0, 0.00025)
        flux_val = base_flux * stellar_trend * transit_factor * (1.0 + noise)
        q_val = 0

        if i in (10, 11):
            time.append(t)
            pdcsap.append(None)
            pdcsap_err.append(None)
            sap.append(None)
            quality.append(1 << 16)
            continue

        if i in (50, 51):
            q_val = (1 << 0) | (1 << 7)
            flux_val *= 1.05

        if i == 250:
            flux_val = base_flux * 1.04

        time.append(t)
        pdcsap.append(flux_val)
        pdcsap_err.append(25.0)
        sap.append(flux_val * 0.995)
        quality.append(q_val)

    return LightCurveData(
        filename="kplr011904151-synthetic_llc.fits",
        mission="Kepler",
        target_name="kplr011904151",
        kic_id=11904151,
        quarter_or_sector=1,
        bjd_ref=2454833.0,
        date_obs_utc="2009-05-13T00:00:00Z",
        date_end_utc="2009-06-15T00:00:00Z",
        flux_unit="e-/s",
        time_unit="d",
        parser_engine="test-fixture",
        total_cadences=len(time),
        valid_cadences=len(time) - 2,
        missing_cadences=2,
        time=time,
        pdcsap_flux=pdcsap,
        pdcsap_flux_err=pdcsap_err,
        sap_flux=sap,
        quality=quality,
    )


class TestPhotometricPreprocessingPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        data_dir = Path(self.tmp.name) / "data"
        (data_dir / "raw" / "kepler" / "kic_11904151").mkdir(parents=True, exist_ok=True)
        self.fits_stub = data_dir / "raw" / "kepler" / "kic_11904151" / "kplr011904151-synthetic_llc.fits"
        self.fits_stub.write_bytes(b"SIMPLE  =                    T")
        self.settings = Settings(
            data_dir=data_dir,
            raw_dir=data_dir / "raw",
            processed_dir=data_dir / "processed",
        )
        self.preprocessor = PhotometricPreprocessor(settings=self.settings)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_full_pipeline_preserves_transit_and_improves_cdpp(self) -> None:
        lc = make_example_kepler_lightcurve()
        raw_snapshot = list(lc.pdcsap_flux)

        cfg = PreprocessingConfig(
            flux_channel="pdcsap",
            quality_mask_mode="default",
            normalization_mode="median",
            sigma_upper=4.5,
            sigma_lower=8.0,
            protect_coherent_dips=True,
            detrend_method="savgol",
            detrend_window_cadences=101,
            detrend_iterations=3,
            period_days=2.4,
            epoch_bjd=132.2,
            transit_duration_hours=2.88,
        )

        result = self.preprocessor.run_on_lightcurve(
            lc, source_fits_path=self.fits_stub, config=cfg, save_outputs=True
        )

        self.assertEqual(lc.pdcsap_flux, raw_snapshot)

        self.assertEqual(result.quality_report.missing_flux_count, 2)
        self.assertEqual(result.quality_report.quality_flagged_count, 2)
        self.assertIn("Attitude tweak", result.quality_report.bitmask_histogram)
        self.assertIn("Cosmic ray in optimal aperture", result.quality_report.bitmask_histogram)

        self.assertGreaterEqual(result.outlier_report.upper_outliers_flagged, 1)
        self.assertEqual(result.outlier_report.lower_outliers_flagged, 0)

        self.assertGreater(result.noise_metrics.noise_improvement_factor, 1.5)
        self.assertLess(
            result.noise_metrics.processed_mad_ppm,
            result.noise_metrics.raw_mad_ppm,
        )
        self.assertLessEqual(
            result.noise_metrics.processed_cdpp_6_5hr_ppm,
            result.noise_metrics.raw_cdpp_6_5hr_ppm * 1.05,
        )
        self.assertEqual(result.noise_metrics.num_data_gaps, 1)
        self.assertGreater(result.noise_metrics.max_gap_days, 1.0)

        self.assertIsNotNone(result.transit_inspection)
        assert result.transit_inspection is not None
        self.assertTrue(result.transit_inspection.signal_detected)
        self.assertGreater(result.transit_inspection.snr, 15.0)
        self.assertAlmostEqual(result.transit_inspection.depth_ppm, 4000.0, delta=600.0)

        assert result.processed_data_path is not None
        assert result.manifest_path is not None
        self.assertTrue(Path(result.processed_data_path).exists())
        self.assertTrue(Path(result.manifest_path).exists())
        self.assertIn("processed", result.processed_data_path)
        self.assertNotIn("/raw/", result.processed_data_path)

        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["step_logs"]), 6)

    def test_warns_when_detrending_window_is_too_narrow(self) -> None:
        lc = make_example_kepler_lightcurve()
        cfg = PreprocessingConfig(
            detrend_method="savgol",
            detrend_window_cadences=11,
            transit_duration_hours=3.0,
            period_days=2.4,
            epoch_bjd=132.2,
        )
        result = self.preprocessor.run_on_lightcurve(
            lc, source_fits_path=self.fits_stub, config=cfg, save_outputs=False
        )
        detrend_log = next(s for s in result.step_logs if s.operation == "iterative_gap_aware_detrending")
        self.assertGreaterEqual(len(detrend_log.warnings), 1)

    def test_reproducibility_identical_across_repeated_runs(self) -> None:
        lc = make_example_kepler_lightcurve()
        cfg = PreprocessingConfig(period_days=2.4, epoch_bjd=132.2)
        run1 = self.preprocessor.run_on_lightcurve(
            lc, source_fits_path=self.fits_stub, config=cfg, save_outputs=False
        )
        run2 = self.preprocessor.run_on_lightcurve(
            lc, source_fits_path=self.fits_stub, config=cfg, save_outputs=False
        )
        self.assertEqual(run1.config.config_hash(), run2.config.config_hash())
        self.assertEqual(run1.processed_flux, run2.processed_flux)
        self.assertEqual(run1.trend_model, run2.trend_model)

    def test_bls_period_search_recovers_unknown_period(self) -> None:
        lc = make_example_kepler_lightcurve(period_days=1.85, transit_depth=0.008)
        cfg = PreprocessingConfig(
            period_days=None,
            run_bls_search=True,
            bls_min_period_days=1.0,
            bls_max_period_days=4.0,
        )
        result = self.preprocessor.run_on_lightcurve(
            lc, source_fits_path=self.fits_stub, config=cfg, save_outputs=False
        )
        assert result.transit_inspection is not None
        self.assertTrue(result.transit_inspection.signal_detected)
        self.assertAlmostEqual(result.transit_inspection.period_days, 1.85, delta=0.08)

    def test_cadence_aware_detrending_scales_for_2min_tess(self) -> None:
        dt_2min = 2.0 / (60.0 * 24.0)  # 2-minute TESS cadence in days
        num = 3000  # ~4.16 days
        rng = random.Random(99)
        time = [1500.0 + i * dt_2min for i in range(num)]
        flux = [
            10000.0 * (1.0 + 0.002 * math.sin(2.0 * math.pi * (t - 1500.0) / 3.0) + rng.gauss(0.0, 0.0002))
            for t in time
        ]
        lc_tess = LightCurveData(
            filename="tess_synthetic_s_lc.fits",
            mission="TESS",
            target_name="TIC 150428135",
            kic_id=None,
            quarter_or_sector=5,
            bjd_ref=2457000.0,
            date_obs_utc="2019-01-01T00:00:00Z",
            date_end_utc="2019-01-05T00:00:00Z",
            flux_unit="e-/s",
            time_unit="d",
            parser_engine="test-fixture",
            total_cadences=num,
            valid_cadences=num,
            missing_cadences=0,
            time=time,
            pdcsap_flux=flux,
            pdcsap_flux_err=[2.0] * num,
            sap_flux=flux,
            quality=[0] * num,
        )
        cfg = PreprocessingConfig(detrend_window_hours=48.0, run_bls_search=False)
        res = self.preprocessor.run_on_lightcurve(
            lc_tess, source_fits_path=self.fits_stub, config=cfg, save_outputs=False
        )
        detrend_step = next(s for s in res.step_logs if s.operation == "iterative_gap_aware_detrending")
        eff_cadences = int(detrend_step.parameters["effective_window_cadences"])
        self.assertGreater(eff_cadences, 1000)
        self.assertLess(res.noise_metrics.processed_cdpp_6_5hr_ppm, res.noise_metrics.raw_cdpp_6_5hr_ppm)


if __name__ == "__main__":
    unittest.main()
