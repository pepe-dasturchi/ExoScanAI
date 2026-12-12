"""Comprehensive endpoint, validation, caching, async job, and ML inference tests for FastAPI backend."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import math
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_fastapi_test_environment() -> bool:
    """Return True if real FastAPI+TestClient are installed, else register lightweight shim for stdlib runs."""
    try:
        for pkg in ("fastapi", "httpx", "pydantic"):
            mod = importlib.import_module(pkg)
            if getattr(mod, "__spec__", None) is None:
                return False
        return True
    except ImportError:
        pass

    pydantic_mod = types.ModuleType("pydantic")

    class _FieldInfo:
        def __init__(self, default=..., **kwargs):
            self.default = default
            self.kwargs = kwargs

    def _Field(default=..., **kwargs):
        return _FieldInfo(default, **kwargs)

    class _ConfigDict(dict):
        pass

    class _BaseModel:
        def __init__(self, **data):
            cls_ann = {}
            for base in reversed(type(self).__mro__):
                cls_ann.update(getattr(base, "__annotations__", {}))
            for name in cls_ann:
                val = getattr(type(self), name, None)
                if name in data:
                    setattr(self, name, data[name])
                elif isinstance(val, _FieldInfo):
                    if val.default is ...:
                        raise ValueError(f"Missing required field: {name}")
                    setattr(self, name, val.default)
                else:
                    setattr(self, name, val)

        def model_dump(self, mode: str | None = None):
            out = {}
            for k, v in self.__dict__.items():
                out[k] = v.value if hasattr(v, "value") else v
            return out

    def _noop_decorator(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap

    setattr(pydantic_mod, "BaseModel", _BaseModel)
    setattr(pydantic_mod, "Field", _Field)
    setattr(pydantic_mod, "ConfigDict", _ConfigDict)
    setattr(pydantic_mod, "field_validator", _noop_decorator)
    setattr(pydantic_mod, "model_validator", _noop_decorator)

    fastapi_mod = types.ModuleType("fastapi")
    fastapi_exc = types.ModuleType("fastapi.exceptions")
    fastapi_cors = types.ModuleType("fastapi.middleware.cors")
    fastapi_mw = types.ModuleType("fastapi.middleware")
    fastapi_resp = types.ModuleType("fastapi.responses")

    class _HTTPException(Exception):
        def __init__(self, status_code: int, detail: str = ""):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class _JSONResponse:
        def __init__(self, status_code: int = 200, content=None):
            self.status_code = status_code
            self.content = content

    class _APIRouter:
        def __init__(self, prefix: str = "", tags=None):
            self.prefix = prefix
            self.routes = []

        def get(self, path: str, **_kwargs):
            def _dec(fn):
                self.routes.append(("GET", self.prefix + path, fn))
                return fn
            return _dec

        def post(self, path: str, **_kwargs):
            def _dec(fn):
                self.routes.append(("POST", self.prefix + path, fn))
                return fn
            return _dec

    class _FastAPI:
        def __init__(self, **_kwargs):
            self.routes = []
            self.handlers = {}

        def add_middleware(self, *_args, **_kwargs):
            return None

        def middleware(self, *_args, **_kwargs):
            return _noop_decorator()

        def exception_handler(self, exc_cls):
            def _dec(fn):
                self.handlers[exc_cls] = fn
                return fn
            return _dec

        def include_router(self, router: _APIRouter):
            self.routes.extend(router.routes)

    def _ParamDefault(default=..., **_kwargs):
        return default

    setattr(fastapi_mod, "APIRouter", _APIRouter)
    setattr(fastapi_mod, "FastAPI", _FastAPI)
    setattr(fastapi_mod, "HTTPException", _HTTPException)
    setattr(fastapi_mod, "Query", _ParamDefault)
    setattr(fastapi_mod, "Path", _ParamDefault)
    setattr(fastapi_mod, "Request", object)
    setattr(fastapi_mod, "status", types.SimpleNamespace(HTTP_202_ACCEPTED=202))
    setattr(fastapi_exc, "RequestValidationError", ValueError)
    setattr(fastapi_cors, "CORSMiddleware", object)
    setattr(fastapi_resp, "JSONResponse", _JSONResponse)

    sys.modules["pydantic"] = pydantic_mod
    sys.modules["fastapi"] = fastapi_mod
    sys.modules["fastapi.exceptions"] = fastapi_exc
    sys.modules["fastapi.middleware"] = fastapi_mw
    sys.modules["fastapi.middleware.cors"] = fastapi_cors
    sys.modules["fastapi.responses"] = fastapi_resp
    return False


REAL_FASTAPI = _ensure_fastapi_test_environment()


def _make_sample_fits_bytes(period_days: float = 3.5, depth_frac: float = 0.01) -> bytes:
    import math
    import random
    import struct
    from tests.unit.test_acquisition_mocked import _fits_card, _pad_data_block, _pad_fits_block

    kepid = 11904151
    n_points = 320
    dt = 0.020434
    rng = random.Random(42)

    primary_cards = b"".join(
        [
            _fits_card("SIMPLE", True),
            _fits_card("BITPIX", 8),
            _fits_card("NAXIS", 0),
            _fits_card("EXTEND", True),
            _fits_card("MISSION", "Kepler"),
            _fits_card("TELESCOP", "Kepler"),
            _fits_card("INSTRUME", "Kepler Photometer"),
            _fits_card("OBJECT", f"kplr{kepid:09d}"),
            _fits_card("KEPLERID", kepid),
            _fits_card("QUARTER", 1),
            _fits_card("ORIGIN", "NASA/Ames"),
            b"END".ljust(80),
        ]
    )
    primary_hdr = _pad_fits_block(primary_cards)

    rows = []
    epoch_bjd = 132.2
    duration_days = 0.14
    for i in range(n_points):
        t = 131.5 + i * dt
        phase = ((t - epoch_bjd + 0.5 * period_days) % period_days) / period_days - 0.5
        in_transit = abs(phase * period_days) <= (duration_days / 2.0)
        transit = (1.0 - depth_frac) if in_transit else 1.0
        trend = 1.0 + 0.002 * math.sin(2.0 * math.pi * (t - 131.5) / 5.0)
        flux = 10000.0 * trend * transit * (1.0 + rng.gauss(0.0, 0.0003))
        rows.append((t, flux, 1.5, flux * 0.995, 0))

    row_fmt = ">dffdi"
    row_size = struct.calcsize(row_fmt)
    table_bytes = b"".join(struct.pack(row_fmt, *r) for r in rows)

    ext_cards = b"".join(
        [
            _fits_card("XTENSION", "BINTABLE"),
            _fits_card("BITPIX", 8),
            _fits_card("NAXIS", 2),
            _fits_card("NAXIS1", row_size),
            _fits_card("NAXIS2", len(rows)),
            _fits_card("PCOUNT", 0),
            _fits_card("GCOUNT", 1),
            _fits_card("TFIELDS", 5),
            _fits_card("EXTNAME", "LIGHTCURVE"),
            _fits_card("TTYPE1", "TIME"),
            _fits_card("TFORM1", "1D"),
            _fits_card("TTYPE2", "PDCSAP_FLUX"),
            _fits_card("TFORM2", "1E"),
            _fits_card("TTYPE3", "PDCSAP_FLUX_ERR"),
            _fits_card("TFORM3", "1E"),
            _fits_card("TTYPE4", "SAP_FLUX"),
            _fits_card("TFORM4", "1D"),
            _fits_card("TTYPE5", "QUALITY"),
            _fits_card("TFORM5", "1J"),
            _fits_card("BJDREFI", 2454833),
            _fits_card("BJDREFF", 0.0),
            _fits_card("DATE-OBS", "2009-05-13T00:00:00Z"),
            _fits_card("DATE-END", "2009-06-15T00:00:00Z"),
            b"END".ljust(80),
        ]
    )
    ext_hdr = _pad_fits_block(ext_cards)
    return primary_hdr + ext_hdr + _pad_data_block(table_bytes)


def _train_temp_artifacts(repo_tmp: Path) -> None:
    from ml.data.labeling import BLS_PHOTOMETRIC_FEATURES, KoiRecord
    from ml.models.cnn_1d import OneDCNNModel
    from ml.models.logistic_regression import LogisticRegressionModel
    from ml.models.random_forest import RandomForestModel
    from ml.models.tabular_preprocess import TabularFeatureTransformer
    from ml.models.xgboost_model import XGBoostModel

    records = []
    for i in range(40):
        is_pos = i % 2 == 0
        records.append(
            KoiRecord(
                kepoi_name=f"K00{(100 + i):03d}.01",
                kepid=100000 + i,
                koi_disposition="CONFIRMED" if is_pos else "FALSE POSITIVE",
                label=1 if is_pos else 0,
                koi_period=4.2 if is_pos else 1.3,
                koi_time0bk=132.0,
                koi_duration=3.0,
                koi_depth=450.0 if is_pos else 24000.0,
                koi_model_snr=42.0 if is_pos else 140.0,
                koi_impact=0.25 if is_pos else 0.92,
                koi_ror=0.021 if is_pos else 0.34,
                koi_dor=12.0 if is_pos else 3.2,
                koi_steff=5700.0,
                koi_slogg=4.4,
                koi_srad=1.0,
                koi_kepmag=11.0,
            )
        )

    ml_data_dir = repo_tmp / "data" / "ml"
    ml_data_dir.mkdir(parents=True, exist_ok=True)
    (ml_data_dir / "koi_catalog_cohort.json").write_text(
        json.dumps([
            {
                "kepoi_name": r.kepoi_name,
                "kepid": r.kepid,
                "koi_disposition": r.koi_disposition,
                "koi_period": r.koi_period,
                "koi_time0bk": r.koi_time0bk,
                "koi_duration": r.koi_duration,
                "koi_depth": r.koi_depth,
                "koi_model_snr": r.koi_model_snr,
                "koi_impact": r.koi_impact,
                "koi_ror": r.koi_ror,
                "koi_dor": r.koi_dor,
                "koi_steff": r.koi_steff,
                "koi_slogg": r.koi_slogg,
                "koi_srad": r.koi_srad,
                "koi_kepmag": r.koi_kepmag,
            }
            for r in records
        ]),
        encoding="utf-8",
    )

    tf = TabularFeatureTransformer().fit(records)
    x_std = tf.transform(records, standardize=True)
    x_raw = tf.transform(records, standardize=False)
    y = [r.label for r in records]

    art_dir = repo_tmp / "ml" / "models" / "artifacts" / "latest"
    art_dir.mkdir(parents=True, exist_ok=True)
    tf.save(art_dir / "tabular_transformer.json")
    LogisticRegressionModel(c_reg=1.0, max_iter=120).fit(x_std, y).save(art_dir / "logistic_regression.json")
    RandomForestModel(n_estimators=10, max_depth=3, seed=42).fit(x_raw, y).save(art_dir / "random_forest.json")
    XGBoostModel(n_estimators=10, max_depth=3, seed=42).fit(x_raw, y).save(art_dir / "xgboost.json")

    bls_tf = TabularFeatureTransformer(feature_names=BLS_PHOTOMETRIC_FEATURES).fit(records)
    bls_x_raw = bls_tf.transform(records, standardize=False)
    bls_tf.save(art_dir / "bls_transformer.json")
    XGBoostModel(n_estimators=10, max_depth=3, seed=42).fit(bls_x_raw, y).save(art_dir / "bls_xgboost.json")
    (art_dir / "bls_platt_calibrators.json").write_text(
        json.dumps({"xgboost": {"coef": 1.0, "intercept": -0.2}}),
        encoding="utf-8",
    )

    cnn_views = [
        [
            [-1.0 if 28 <= j <= 34 else 0.0 for j in range(64)],
            [-1.0 * math.exp(-((j - 31) ** 2) / 14.0) for j in range(64)],
            [0.01 if r.label == 1 else 0.35 for _ in range(64)],
        ]
        for r in records[:10]
    ]
    OneDCNNModel(epochs=10, lr=0.02, seed=42).fit(cnn_views, y[:10]).save(art_dir / "cnn_1d.json")

    run_dir = repo_tmp / "ml" / "experiments" / "runs" / "latest"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "evaluation_report.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "run_id": "latest",
            "seed": 42,
            "tabular_catalog_track": {
                "split_summary": {"star_overlap_train_test": 0},
                "models": {
                    "logistic_regression": {"display_name": "Logistic Regression", "validation_pr_auc": 0.9, "test_metrics": {"threshold": 0.45, "precision": 0.9, "recall": 0.9, "f1": 0.9, "pr_auc": 0.92}},
                    "random_forest": {"display_name": "Random Forest", "validation_pr_auc": 0.95, "test_metrics": {"threshold": 0.42, "precision": 0.92, "recall": 0.95, "f1": 0.93, "pr_auc": 0.96}},
                    "xgboost": {"display_name": "XGBoost", "validation_pr_auc": 0.94, "test_metrics": {"threshold": 0.40, "precision": 0.91, "recall": 0.95, "f1": 0.93, "pr_auc": 0.95}},
                },
            },
            "lightcurve_cnn_track": {
                "split_summary": {"star_overlap_train_test": 0},
                "models": {
                    "cnn_1d": {"display_name": "1D-CNN", "validation_pr_auc": 0.8, "test_metrics": {"threshold": 0.5, "precision": 0.75, "recall": 0.8, "f1": 0.77, "pr_auc": 0.81}},
                },
            },
        }),
        encoding="utf-8",
    )


class TestFastApiBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        (self.tmp_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (self.tmp_root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (self.tmp_root / "data" / "targets_seed.json").write_text(
            json.dumps([{"identifier": "Kepler-10", "kic_id": 11904151, "koi": "KOI-72", "mission": "Kepler", "notes": "Rocky planet"}]),
            encoding="utf-8",
        )
        _train_temp_artifacts(self.tmp_root)

        self._old_env = os.environ.get("EXO_SCAN_DATA_DIR")
        os.environ["EXO_SCAN_DATA_DIR"] = str(self.tmp_root / "data")

        from app.config import Settings
        from app.core.cache import get_api_cache

        get_api_cache().invalidate()
        self._orig_default_root = Settings.from_env

        def _patched_from_env(cls=Settings):
            s = self._orig_default_root()
            s.repo_root = self.tmp_root
            s.data_dir = self.tmp_root / "data"
            s.raw_dir = self.tmp_root / "data" / "raw"
            s.processed_dir = self.tmp_root / "data" / "processed"
            s.seed_targets_path = self.tmp_root / "data" / "targets_seed.json"
            return s

        self._patch_settings = patch("app.config.Settings.from_env", side_effect=_patched_from_env)
        self._patch_settings.start()

        from app.acquisition.cache import ObservationCache, compute_sha256

        cache = ObservationCache(self.tmp_root / "data" / "raw")
        fits_dir = cache.target_dir("Kepler", "kepler_10_kic11904151")
        fits_path = fits_dir / "kplr011904151-2009166043257_llc.fits"
        fits_path.write_bytes(_make_sample_fits_bytes(period_days=3.5, depth_frac=0.012))
        real_sha = compute_sha256(fits_path)

        prov_path = fits_dir / "kplr011904151-2009166043257_llc.fits.provenance.json"
        prov_obj = {
            "schema_version": "1.0",
            "query_identifier": "Kepler-10",
            "canonical_name": "Kepler-10",
            "kic_id": 11904151,
            "tic_id": None,
            "mast_target_name": "kplr011904151",
            "ra_deg": 285.6794,
            "dec_deg": 50.2413,
            "mission": "Kepler",
            "obsid": 1001,
            "obs_id": "kplr011904151_lc_Q1",
            "filename": fits_path.name,
            "cadence_type": "long",
            "quarter_or_sector": 1,
            "t_min_mjd": 54964.0,
            "t_max_mjd": 54997.0,
            "t_exptime_sec": 1765.5,
            "date_obs_utc": "2009-05-13T00:00:00Z",
            "date_end_utc": "2009-06-15T00:00:00Z",
            "bjd_ref": 2454833,
            "total_cadences": 320,
            "valid_cadences": 320,
            "missing_cadences": 0,
            "archive_source": "NASA MAST CAOM",
            "provenance_name": "Kepler",
            "project": "Kepler",
            "instrument_name": "Kepler",
            "mast_uri": "mast:KEPLER/url/kplr011904151",
            "source_url": "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:KEPLER",
            "local_fits_path": str(fits_path),
            "sha256": real_sha,
            "file_size_bytes": fits_path.stat().st_size,
            "downloaded_at_utc": "2026-12-07T00:00:00Z",
            "cache_hit": True,
            "parser_engine": "pure-python-fits",
            "fits_headers": {},
            "licensing_and_attribution": {"policy": "NASA Open Data"},
        }
        prov_path.write_text(json.dumps(prov_obj), encoding="utf-8")

        cache.register(
            cache_key=f"Kepler:1001:{fits_path.name}",
            fits_path=fits_path,
            provenance_path=prov_path,
            sha256=real_sha,
            obs_id="kplr011904151_lc_Q1",
            mission="Kepler",
        )

    def tearDown(self) -> None:
        self._patch_settings.stop()
        if self._old_env is None:
            os.environ.pop("EXO_SCAN_DATA_DIR", None)
        else:
            os.environ["EXO_SCAN_DATA_DIR"] = self._old_env
        self._tmp.cleanup()

    def _mock_tap(self, adql: str):
        q = adql.lower()
        if "from keplernames" in q:
            return [{"kepid": 11904151, "koi_name": "K00072.01", "kepler_name": "Kepler-10 b"}]
        if "from pscomppars" in q:
            return [{
                "pl_name": "Kepler-10 b",
                "hostname": "Kepler-10",
                "ra": 285.6794,
                "dec": 50.2413,
                "pl_orbper": 0.837491,
                "pl_rade": 1.47,
                "pl_bmasse": 3.26,
                "pl_eqt": 2188.0,
                "st_teff": 5708.0,
                "st_rad": 1.065,
                "st_mass": 0.91,
                "sy_dist": 186.5,
                "disc_year": 2011,
                "disc_facility": "Kepler",
            }]
        if "from cumulative" in q:
            rows = [
                {
                    "kepoi_name": "K00072.01",
                    "kepid": 11904151,
                    "koi_disposition": "CONFIRMED",
                    "koi_period": 0.837491,
                    "koi_time0bk": 131.57,
                    "koi_duration": 1.81,
                    "koi_depth": 195.0,
                    "koi_model_snr": 88.2,
                    "koi_impact": 0.2,
                    "koi_ror": 0.013,
                    "koi_dor": 3.6,
                    "koi_steff": 5708.0,
                    "koi_slogg": 4.35,
                    "koi_srad": 1.065,
                    "koi_kepmag": 10.96,
                },
                {
                    "kepoi_name": "K00008.01",
                    "kepid": 5903312,
                    "koi_disposition": "CANDIDATE",
                    "koi_period": 1.16,
                    "koi_time0bk": 132.0,
                    "koi_duration": 1.9,
                    "koi_depth": 117.0,
                    "koi_model_snr": 15.8,
                    "koi_impact": 0.3,
                    "koi_ror": 0.011,
                    "koi_dor": 4.2,
                    "koi_steff": 5800.0,
                    "koi_slogg": 4.4,
                    "koi_srad": 1.0,
                    "koi_kepmag": 12.1,
                },
            ]
            if "kepid=11904151" in q or "kepid = 11904151" in q:
                return [r for r in rows if r["kepid"] == 11904151]
            if "'candidate'" in q:
                return [r for r in rows if r["koi_disposition"] == "CANDIDATE"]
            return rows
        return []

    def _mock_mast_invoke(self, service: str, params: dict, **_kwargs):
        if service == "Mast.Name.Lookup":
            return {"resolvedCoordinate": [{"canonicalName": "Kepler-10", "ra": 285.6794, "dec": 50.2413}]}
        if service == "Mast.Caom.Filtered":
            return {
                "data": [
                    {
                        "obsid": 1001,
                        "obs_id": "kplr011904151_lc_Q1",
                        "target_name": "kplr011904151",
                        "t_min": 54964.0,
                        "t_max": 54997.0,
                        "t_exptime": 1765.5,
                        "obs_collection": "Kepler",
                        "dataproduct_type": "timeseries",
                        "provenance_name": "Kepler",
                        "project": "Kepler",
                        "instrument_name": "Kepler",
                    }
                ]
            }
        if service == "Mast.Caom.Products":
            return {
                "data": [
                    {
                        "obsID": 1001,
                        "obs_id": "kplr011904151_lc_Q1",
                        "productFilename": "kplr011904151-2009166043257_llc.fits",
                        "dataURI": "mast:KEPLER/url/kplr011904151",
                        "size": 50000,
                        "description": "Light curve",
                    }
                ]
            }
        return {"data": []}

    def test_all_fastapi_routes_and_contracts(self) -> None:
        from app.api.routes import detection, health, lightcurves, ml, targets
        from app.core.errors import ApiDomainError
        from app.main import create_app
        from app.schemas.lightcurves import DetectionAnalyzeRequest
        from app.schemas.ml import PredictionRequest

        app = create_app()
        expected = {
            ("GET", "/health"),
            ("GET", "/api/targets/search"),
            ("GET", "/api/targets/{target_id}"),
            ("GET", "/api/lightcurves/{target_id}"),
            ("POST", "/api/detection/analyze"),
            ("GET", "/api/detection/jobs/{job_id}"),
            ("GET", "/api/candidates"),
            ("GET", "/api/models"),
            ("POST", "/api/predictions"),
            ("GET", "/api/experiments"),
        }
        if REAL_FASTAPI:
            registered = {
                (m.upper(), p)
                for p, path_item in app.openapi().get("paths", {}).items()
                for m in path_item.keys()
                if m.lower() in {"get", "post", "put", "delete", "patch"}
            }
            self.assertTrue(expected.issubset(registered))
            from fastapi.testclient import TestClient

            with TestClient(app) as client:
                resp_h = client.get("/health")
                self.assertEqual(resp_h.status_code, 200)
                self.assertEqual(resp_h.json()["status"], "ok")
                resp_pred = client.post(
                    "/api/predictions",
                    json={
                        "model_name": "xgboost",
                        "run_id": "latest",
                        "feature_track": "bls_photometric",
                        "mission_hint": "TESS",
                        "features": {
                            "koi_period": 3.5,
                            "koi_duration": 2.8,
                            "koi_depth": 1200.0,
                            "koi_model_snr": 24.0,
                            "duty_cycle": 0.0333,
                            "koi_steff": 5600.0,
                            "koi_slogg": 4.4,
                            "koi_srad": 1.0,
                            "koi_kepmag": 11.2,
                        },
                    },
                )
                self.assertEqual(resp_pred.status_code, 200)
                pred_body = resp_pred.json()
                self.assertEqual(pred_body["input_source"], "bls_photometric_9feat_parity")
                self.assertIsNotNone(pred_body["uncertainty"]["platt_recalibrated_score"])
                self.assertTrue(
                    any("Cross-mission domain shift (TESS)" in n for n in pred_body["uncertainty"]["notes"])
                )
        else:
            registered = {(m, p) for m, p, _ in getattr(app, "routes", [])}
            self.assertTrue(expected.issubset(registered))

        with (
            patch("app.acquisition.nasa_clients.NasaExoplanetArchiveClient.query_tap", side_effect=self._mock_tap),
            patch("app.acquisition.nasa_clients.NasaMastClient.invoke", side_effect=self._mock_mast_invoke),
        ):
            h = asyncio.run(health.health_check())
            self.assertEqual(h["status"], "ok")
            self.assertTrue(h["ml_artifacts_ready"])
            self.assertIn("random_forest", h["available_models"])

            s1 = asyncio.run(targets.api_search_targets(q="Kepler-10", limit=10))
            self.assertFalse(s1["cached"])
            self.assertEqual(s1["results"][0]["kic_id"], 11904151)
            s2 = asyncio.run(targets.api_search_targets(q="Kepler-10", limit=10))
            self.assertTrue(s2["cached"])

            t_detail = asyncio.run(targets.api_get_target(target_id="Kepler-10", include_products=True))
            self.assertEqual(t_detail["target"]["canonical_name"], "Kepler-10")
            self.assertEqual(t_detail["koi_entries"][0]["kepoi_name"], "K00072.01")

            cands = asyncio.run(targets.api_list_candidates(disposition="CANDIDATE", min_snr=10.0, max_period=5.0, limit=10, offset=0))
            self.assertEqual(cands["disposition_filter"], "CANDIDATE")
            self.assertEqual(cands["candidates"][0]["kepoi_name"], "K00008.01")

            from app.acquisition.models import CadenceType, MissionType
            lc = asyncio.run(
                lightcurves.api_get_lightcurve(
                    target_id="Kepler-10",
                    mission=MissionType.KEPLER,
                    cadence=CadenceType.LONG,
                    product_filename=None,
                    max_points=2500,
                    force_refresh=False,
                )
            )
            self.assertTrue(lc["cache_hit"])
            self.assertEqual(len(lc["lightcurve"]["time"]), 320)

            async_req = DetectionAnalyzeRequest(
                target_id="Kepler-10",
                async_mode=True,
                period_days=3.5,
                run_bls_search=False,
                detrend_method="running_median",
                ml_model_name="random_forest",
            )
            accepted = asyncio.run(detection.api_analyze_detection(async_req))
            self.assertEqual(accepted.status_code, 202)
            accepted_payload = (
                json.loads(accepted.body.decode("utf-8"))
                if hasattr(accepted, "body")
                else accepted.content
            )
            job_id = accepted_payload["job_id"]
            polled = None
            for _ in range(60):
                polled = asyncio.run(detection.api_get_detection_job(job_id=job_id))
                if polled["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertIsNotNone(polled)
            self.assertEqual(polled["status"], "completed")
            self.assertEqual(polled["progress_percent"], 100)
            self.assertTrue(polled["result"]["preprocessing"]["transit_inspection"]["signal_detected"])
            self.assertEqual(len(polled["result"]["cnn_lightcurve_channels"]), 3)
            self.assertEqual(len(polled["result"]["cnn_lightcurve_channels"][0]), 64)

            ml_cls = polled["result"]["ml_classification"]
            self.assertEqual(ml_cls["status"], "completed")
            self.assertEqual(ml_cls["cnn_preprocessing_parity"], "recomputed_with_canonical_spec")
            self.assertIsNotNone(ml_cls["tabular_prediction"])
            self.assertIsNotNone(ml_cls["cnn_prediction"])
            self.assertIn("confidence_tier", ml_cls["tabular_prediction"]["uncertainty"])
            self.assertTrue(ml_cls["tabular_prediction"]["uncertainty"]["preprocessing_parity_verified"])
            self.assertIsNotNone(ml_cls["consensus"])

            models_resp = asyncio.run(ml.api_list_models(run_id="latest"))
            self.assertEqual(models_resp["count"], 4)
            exp_resp = asyncio.run(ml.api_list_experiments(run_id="latest"))
            self.assertEqual(exp_resp["selected_run_id"], "latest")

            pred_rf = asyncio.run(ml.api_predict_transit(PredictionRequest(model_name="random_forest", run_id="latest", kepoi_name="K00072.01")))
            self.assertFalse(pred_rf["is_calibrated_probability"])
            self.assertGreaterEqual(pred_rf["ranking_score"], 0.0)
            self.assertLessEqual(pred_rf["ranking_score"], 1.0)
            self.assertTrue(pred_rf["uncertainty"]["preprocessing_parity_verified"])
            self.assertIsNotNone(pred_rf["uncertainty"]["ensemble_agreement"])
            self.assertIsNotNone(pred_rf["uncertainty"]["ensemble_ci95"])

            pred_cnn = asyncio.run(
                ml.api_predict_transit(
                    PredictionRequest(
                        model_name="cnn_1d",
                        run_id="latest",
                        lightcurve_channels=polled["result"]["cnn_lightcurve_channels"],
                    )
                )
            )
            self.assertEqual(pred_cnn["model_name"], "cnn_1d")
            self.assertFalse(pred_cnn["is_calibrated_probability"])

            with self.assertRaises(ApiDomainError) as bad_cnn_ctx:
                asyncio.run(
                    ml.api_predict_transit(
                        PredictionRequest(
                            model_name="cnn_1d",
                            run_id="latest",
                            lightcurve_channels=[[0.0] * 10, [0.0] * 10, [0.0] * 10],
                        )
                    )
                )
            self.assertEqual(bad_cnn_ctx.exception.status_code, 422)

            with self.assertRaises(ApiDomainError) as ctx:
                asyncio.run(detection.api_get_detection_job(job_id="00000000"))
            self.assertEqual(ctx.exception.status_code, 404)

    def test_missing_ml_artifacts_never_fake_scores_and_mast_error_is_surfaced(self) -> None:
        from app.acquisition.exceptions import ArchiveTimeoutError, ObservationUnavailableError
        from app.core.errors import map_acquisition_error
        from app.services.detection_service import run_detection_analysis
        from app.services.target_service import get_target_profile

        with (
            patch("app.acquisition.nasa_clients.NasaExoplanetArchiveClient.query_tap", side_effect=self._mock_tap),
            patch("app.acquisition.nasa_clients.NasaMastClient.invoke", side_effect=self._mock_mast_invoke),
        ):
            res = run_detection_analysis(
                "Kepler-10",
                period_days=3.5,
                run_bls_search=False,
                ml_run_id="missing_run_dir",
            )
            self.assertEqual(res["ml_classification"]["status"], "unavailable")
            self.assertIsNone(res["ml_classification"]["tabular_prediction"])
            self.assertIsNone(res["ml_classification"]["cnn_prediction"])
            self.assertIn("not found", res["ml_classification"]["error"].lower())

        with (
            patch("app.acquisition.nasa_clients.NasaExoplanetArchiveClient.query_tap", side_effect=self._mock_tap),
            patch(
                "app.acquisition.service.NasaDataAcquisitionService.list_products",
                side_effect=ObservationUnavailableError("MAST CAOM temporarily offline"),
            ),
        ):
            profile = get_target_profile("Kepler-10", include_products=True)
            self.assertEqual(profile["observations"], [])
            self.assertIn("MAST CAOM temporarily offline", profile["observations_error"])

        mapped = map_acquisition_error(ArchiveTimeoutError("MAST timed out after 30s"))
        self.assertEqual(mapped.status_code, 504)
        self.assertEqual(mapped.code, "NASA_ARCHIVE_TIMEOUT")

    def test_structured_logging_redacts_secrets(self) -> None:
        from app.core.logging import StructuredJsonFormatter, reset_request_id, set_request_id

        fmt = StructuredJsonFormatter()
        tok = set_request_id("req-test-42")
        try:
            rec = logging.LogRecord(
                name="exo_scan.test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="Audit log test",
                args=(),
                exc_info=None,
            )
            rec.structured = {"target": "Kepler-10", "api_key": "secret_value"}
            parsed = json.loads(fmt.format(rec))
            self.assertEqual(parsed["request_id"], "req-test-42")
            self.assertEqual(parsed["api_key"], "[REDACTED]")
            self.assertEqual(parsed["target"], "Kepler-10")
        finally:
            reset_request_id(tok)


if __name__ == "__main__":
    unittest.main()
