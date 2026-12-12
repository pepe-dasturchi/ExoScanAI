"""Live NASA archive integration test using real Kepler-10 MAST observations.

Run explicitly via:
    RUN_INTEGRATION_TESTS=1 bash scripts/test.sh
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from app.acquisition import CadenceType, MissionType, NasaDataAcquisitionService
from app.config import Settings
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig


@unittest.skipUnless(
    os.getenv("RUN_INTEGRATION_TESTS") == "1",
    "Set RUN_INTEGRATION_TESTS=1 to run live NASA MAST & Exoplanet Archive integration tests.",
)
class TestNasaLiveIntegration(unittest.TestCase):
    def test_real_kepler10_search_download_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            settings = Settings(
                data_dir=data_dir,
                raw_dir=data_dir / "raw",
                processed_dir=data_dir / "processed",
                max_file_size_mb=5.0,
            )
            service = NasaDataAcquisitionService(settings=settings)

            target = service.search_target("Kepler-10")
            self.assertEqual(target.kic_id, 11904151)
            self.assertGreaterEqual(len(target.planets), 2)

            _, first_downloads = service.download_observations(
                "Kepler-10",
                mission=MissionType.KEPLER,
                cadence=CadenceType.LONG,
                max_files=1,
            )
            self.assertEqual(len(first_downloads), 1)
            dl = first_downloads[0]
            self.assertFalse(dl.cache_hit)
            self.assertEqual(dl.provenance.kic_id, 11904151)
            self.assertGreater(dl.provenance.valid_cadences, 100)

            lc = service.load_lightcurve(Path(dl.local_fits_path))
            self.assertEqual(lc.kic_id, 11904151)
            self.assertGreater(len(lc.time), 100)

            prep_cfg = PreprocessingConfig(
                period_days=0.8374907,
                transit_duration_hours=1.8,
                detrend_window_cadences=61,
            )
            prep_res = PhotometricPreprocessor(settings=settings).run_on_fits(
                Path(dl.local_fits_path), config=prep_cfg, save_outputs=True
            )
            self.assertGreater(len(prep_res.processed_time), 100)
            self.assertIsNotNone(prep_res.manifest_path)
            self.assertTrue(Path(prep_res.manifest_path or "").exists())

            _, second_downloads = service.download_observations(
                "Kepler-10",
                mission=MissionType.KEPLER,
                cadence=CadenceType.LONG,
                max_files=1,
            )
            self.assertTrue(second_downloads[0].cache_hit)

    def test_real_kepler10_full_detection_and_ml_workflow(self) -> None:
        from app.config import Settings
        from app.services.detection_service import run_detection_analysis
        from app.services.target_service import get_target_profile, search_targets
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_data = Path(tmpdir) / "data"
            tmp_data.mkdir(parents=True, exist_ok=True)
            real_repo_root = Path(__file__).resolve().parents[2]
            orig_from_env = Settings.from_env

            def _patched_settings(cls=Settings):
                s = orig_from_env()
                s.repo_root = real_repo_root
                s.data_dir = tmp_data
                s.raw_dir = tmp_data / "raw"
                s.processed_dir = tmp_data / "processed"
                return s

            with patch("app.config.Settings.from_env", side_effect=_patched_settings):
                search_res = search_targets("Kepler-10", limit=5)
                self.assertGreaterEqual(search_res["count"], 1)
                self.assertEqual(search_res["results"][0]["kic_id"], 11904151)

                profile = get_target_profile("Kepler-10", include_products=True)
                self.assertIsNone(profile.get("observations_error"))
                self.assertGreater(len(profile["products"]), 0)

                stages: list[tuple[str, int]] = []
                analysis = run_detection_analysis(
                    "Kepler-10",
                    run_bls_search=True,
                    detrend_window_cadences=101,
                    ml_model_name="random_forest",
                    ml_run_id="latest",
                    stage_cb=lambda st, pct, _det: stages.append((st, pct)),
                )
                self.assertEqual([pct for _, pct in stages], [15, 50, 82, 100])
                ti = analysis["preprocessing"]["transit_inspection"]
                self.assertIsNotNone(ti)
                self.assertGreater(ti["period_days"], 0.1)
                self.assertEqual(len(analysis["cnn_lightcurve_channels"]), 3)
                self.assertEqual(len(analysis["cnn_lightcurve_channels"][0]), 64)

                ml_cls = analysis["ml_classification"]
                self.assertEqual(ml_cls["status"], "completed")
                self.assertIsNotNone(ml_cls["tabular_prediction"])
                self.assertIsNotNone(ml_cls["cnn_prediction"])
                self.assertIn("confidence_tier", ml_cls["tabular_prediction"]["uncertainty"])

    def test_real_tess_toi_search_download_and_domain_shift_inference(self) -> None:
        from app.config import Settings
        from app.services.detection_service import run_detection_analysis
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_data = Path(tmpdir) / "data"
            tmp_data.mkdir(parents=True, exist_ok=True)
            real_repo_root = Path(__file__).resolve().parents[2]
            orig_from_env = Settings.from_env

            def _patched_settings(cls=Settings):
                s = orig_from_env()
                s.repo_root = real_repo_root
                s.data_dir = tmp_data
                s.raw_dir = tmp_data / "raw"
                s.processed_dir = tmp_data / "processed"
                return s

            with patch("app.config.Settings.from_env", side_effect=_patched_settings):
                analysis = run_detection_analysis(
                    "TIC 150428135",
                    mission=MissionType.TESS,
                    cadence=CadenceType.ANY,
                    run_bls_search=True,
                    detrend_window_hours=48.0,
                    ml_model_name="xgboost",
                    ml_run_id="latest",
                )
                self.assertEqual(analysis["target"]["tic_id"], 150428135)
                self.assertEqual(analysis["download"]["provenance"]["mission"], "TESS")
                self.assertGreater(len(analysis["preprocessing"]["processed_time"]), 500)
                ml_cls = analysis["ml_classification"]
                self.assertEqual(ml_cls["status"], "completed")
                tab_pred = ml_cls["tabular_prediction"]
                self.assertEqual(tab_pred["input_source"], "bls_photometric_9feat_parity")
                self.assertTrue(
                    any("Cross-mission domain shift (TESS)" in n for n in tab_pred["uncertainty"]["notes"])
                )


if __name__ == "__main__":
    unittest.main()
