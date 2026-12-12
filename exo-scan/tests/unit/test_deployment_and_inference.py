"""Unit tests for deployment hardening, inference caching, and database migration parity."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.unit.test_fastapi_backend import _ensure_fastapi_test_environment, _train_temp_artifacts

_ensure_fastapi_test_environment()


class TestDeploymentAndInference(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        (self.tmp_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (self.tmp_root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        _train_temp_artifacts(self.tmp_root)

        from app.config import Settings
        from app.core.cache import get_api_cache

        get_api_cache().invalidate()
        self._orig_from_env = Settings.from_env

        def _patched_from_env(cls=Settings):
            s = self._orig_from_env()
            s.repo_root = self.tmp_root
            s.data_dir = self.tmp_root / "data"
            s.raw_dir = self.tmp_root / "data" / "raw"
            s.processed_dir = self.tmp_root / "data" / "processed"
            s.database_url = os.getenv("DATABASE_URL", "")
            return s

        self._patch_settings = patch("app.config.Settings.from_env", side_effect=_patched_from_env)
        self._patch_settings.start()

    def tearDown(self) -> None:
        self._patch_settings.stop()
        self._tmp.cleanup()

    def test_cached_model_loader_avoids_repeated_disk_reads(self) -> None:
        from app.services.ml_inference_service import predict_transit, warmup_models
        from ml.models.random_forest import RandomForestModel

        warmed = warmup_models("latest")
        self.assertEqual(
            set(warmed),
            {"logistic_regression", "random_forest", "xgboost", "cnn_1d"},
        )

        features = {
            "koi_period": 4.2,
            "koi_duration": 3.0,
            "koi_depth": 450.0,
            "koi_model_snr": 42.0,
            "koi_impact": 0.25,
            "koi_ror": 0.021,
            "koi_dor": 12.0,
            "koi_steff": 5700.0,
            "koi_slogg": 4.4,
            "koi_srad": 1.0,
            "koi_kepmag": 11.0,
        }

        with patch.object(
            RandomForestModel, "load", side_effect=AssertionError("Model should be served from cache")
        ):
            res1 = predict_transit(model_name="random_forest", run_id="latest", features=features)
            res2 = predict_transit(model_name="random_forest", run_id="latest", features=features)

        self.assertEqual(res1["ranking_score"], res2["ranking_score"])
        self.assertFalse(res1["is_calibrated_probability"])

    def test_preprocessing_route_rejects_path_traversal_and_non_fits(self) -> None:
        from app.api.routes.preprocessing import _find_cached_fits
        from app.core.errors import ApiDomainError

        for bad_name in ("../secret.fits", "sub/file.fits", "*.fits", "not_fits.txt"):
            with self.assertRaises(ApiDomainError) as ctx:
                _find_cached_fits(bad_name)
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.code, "INVALID_FITS_FILENAME")

        with self.assertRaises(ApiDomainError) as missing_ctx:
            _find_cached_fits("kplr011904151-missing_llc.fits")
        self.assertEqual(missing_ctx.exception.status_code, 404)

    def test_database_url_has_no_hardcoded_credential_and_handles_unset(self) -> None:
        from app.config import Settings
        from app.db.session import check_database_connection

        clean_settings = Settings()
        self.assertEqual(clean_settings.database_url, "")
        self.assertFalse(check_database_connection(""))

    def test_alembic_initial_migration_matches_orm_schema(self) -> None:
        migration_file = BACKEND_DIR / "migrations" / "versions" / "0001_initial_schema.py"
        models_file = BACKEND_DIR / "app" / "db" / "models.py"
        self.assertTrue(migration_file.is_file())
        mig_text = migration_file.read_text(encoding="utf-8")
        mod_text = models_file.read_text(encoding="utf-8")
        for required_col in (
            "canonical_name",
            "kic_id",
            "tic_id",
            "stellar_teff_k",
            "stellar_radius_solar",
            "stellar_mass_solar",
            "distance_pc",
            "exoplanet_metadata",
            "uq_obs_file",
            "provenance_payload",
            "sha256",
        ):
            self.assertIn(required_col, mig_text)
            self.assertIn(required_col, mod_text)


if __name__ == "__main__":
    unittest.main()
