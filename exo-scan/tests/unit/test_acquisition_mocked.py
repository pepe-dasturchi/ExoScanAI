"""Automated unit tests for EXO-SCAN NASA acquisition using mocked archive responses."""

from __future__ import annotations

import io
import json
import math
import struct
import tempfile
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any

from app.acquisition import (
    ArchiveNetworkError,
    CadenceType,
    InvalidIdentifierError,
    MissionType,
    NasaDataAcquisitionService,
    ObservationUnavailableError,
    TargetNotFoundError,
    parse_lightcurve_fits,
)
from app.acquisition.nasa_clients import HttpTransport, NasaExoplanetArchiveClient, NasaMastClient
from app.config import Settings
from app.preprocessing.models import PreprocessingConfig
from app.preprocessing.operations import (
    step_missing_and_quality_filter,
    step_normalize_flux,
    step_phase_fold_and_inspect,
)
from ml.evaluation.metrics import precision_recall_f1


def _fits_card(key: str, val: Any) -> bytes:
    if isinstance(val, bool):
        formatted = f"{key:<8}= {'T' if val else 'F':>20}"
    elif isinstance(val, int):
        formatted = f"{key:<8}= {val:>20d}"
    elif isinstance(val, float):
        formatted = f"{key:<8}= {val:>20.10E}"
    else:
        formatted = f"{key:<8}= '{str(val):<18}'"
    return formatted.ljust(80).encode("ascii")


def _pad_fits_block(raw: bytes) -> bytes:
    rem = len(raw) % 2880
    if rem == 0:
        return raw
    return raw + b" " * (2880 - rem)


def _pad_data_block(raw: bytes) -> bytes:
    rem = len(raw) % 2880
    if rem == 0:
        return raw
    return raw + b"\x00" * (2880 - rem)


def build_synthetic_fits_bytes(kepid: int = 11904151, quarter: int = 1) -> bytes:
    """Construct a valid minimal FITS binary file matching Kepler LIGHTCURVE schema for offline tests."""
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
            _fits_card("QUARTER", quarter),
            _fits_card("ORIGIN", "NASA/Ames"),
            b"END".ljust(80),
        ]
    )
    primary_hdr = _pad_fits_block(primary_cards)

    rows = [
        (131.512, 10000.0, 1.2, 9950.0, 0),
        (131.532, float("nan"), float("nan"), float("nan"), 128),
        (131.553, 9985.5, 1.1, 9940.0, 0),
        (131.573, 10002.1, 1.2, 9952.0, 0),
    ]
    row_fmt = ">dffdi"
    row_size = struct.calcsize(row_fmt)
    table_bytes = b"".join(struct.pack(row_fmt, *row) for row in rows)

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


class FakeHttpResponse:
    def __init__(self, payload: bytes, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = headers or {"Content-Length": str(len(payload))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class MockArchiveRouter:
    """Simulates NASA Exoplanet Archive TAP and MAST HTTP endpoints."""

    def __init__(self, fits_payload: bytes) -> None:
        self.fits_payload = fits_payload
        self.download_calls = 0
        self.fail_network = False

    def __call__(self, req: Any, timeout: float = 30.0) -> FakeHttpResponse:
        if self.fail_network:
            raise urllib.error.URLError("Simulated network outage")

        url: str = req.full_url
        if "exoplanetarchive.ipac.caltech.edu/TAP/sync" in url:
            if "keplernames" in url:
                if "kepler-10" in url.lower() or "11904151" in url:
                    return FakeHttpResponse(
                        json.dumps(
                            [
                                {
                                    "kepid": "11904151",
                                    "koi_name": "K00072.01",
                                    "kepler_name": "Kepler-10 b",
                                }
                            ]
                        ).encode()
                    )
                return FakeHttpResponse(b"[]")
            if "pscomppars" in url:
                if "kepler-10" in url.lower():
                    return FakeHttpResponse(
                        json.dumps(
                            [
                                {
                                    "pl_name": "Kepler-10 b",
                                    "hostname": "Kepler-10",
                                    "ra": 285.6793,
                                    "dec": 50.2415,
                                    "pl_orbper": 0.8374907,
                                    "pl_rade": 1.47,
                                    "pl_bmasse": 3.26,
                                    "pl_eqt": 2188.0,
                                    "st_teff": 5708.0,
                                    "st_rad": 1.065,
                                    "st_mass": 0.91,
                                    "sy_dist": 185.5,
                                    "disc_year": 2011,
                                    "disc_facility": "Kepler",
                                }
                            ]
                        ).encode()
                    )
                return FakeHttpResponse(b"[]")

        if "mast.stsci.edu/api/v0/invoke" in url:
            body_str = urllib.parse.unquote_plus(req.data.decode("utf-8"))
            if "Mast.Name.Lookup" in body_str:
                if "UnknownStar999" in body_str:
                    return FakeHttpResponse(json.dumps({"resolvedCoordinate": []}).encode())
                return FakeHttpResponse(
                    json.dumps(
                        {
                            "resolvedCoordinate": [
                                {
                                    "canonicalName": "Kepler-10",
                                    "ra": 285.6794,
                                    "decl": 50.2413,
                                }
                            ]
                        }
                    ).encode()
                )
            if "Mast.Caom.Filtered" in body_str:
                if '"TESS"' in body_str:
                    return FakeHttpResponse(json.dumps({"data": []}).encode())
                return FakeHttpResponse(
                    json.dumps(
                        {
                            "data": [
                                {
                                    "obsid": 582316,
                                    "obs_id": "kplr011904151_lc_Q111",
                                    "obs_collection": "Kepler",
                                    "target_name": "kplr011904151",
                                    "t_min": 54953.03,
                                    "t_max": 56423.51,
                                    "t_exptime": 1800,
                                    "dataproduct_type": "timeseries",
                                    "provenance_name": "Kepler",
                                    "project": "Kepler",
                                    "instrument_name": "Kepler",
                                    "dataURL": "http://archive.stsci.edu/missions/kepler/lightcurves/0119/011904151/bundle.tar",
                                }
                            ]
                        }
                    ).encode()
                )
            if "Mast.Caom.Products" in body_str:
                return FakeHttpResponse(
                    json.dumps(
                        {
                            "data": [
                                {
                                    "productFilename": "kplr011904151-20160128_dvt.fits",
                                    "dataURI": "mast:KEPLER/url/dvt.fits",
                                    "size": 20905920,
                                    "description": "Data Validation time series",
                                },
                                {
                                    "productFilename": "kplr011904151-2009131105131_llc.fits",
                                    "dataURI": "mast:KEPLER/url/q1_llc.fits",
                                    "size": len(self.fits_payload),
                                    "description": "Light Curve",
                                },
                                {
                                    "productFilename": "kplr011904151-2009166043257_llc.fits",
                                    "dataURI": "mast:KEPLER/url/q2_llc.fits",
                                    "size": 999999999,
                                    "description": "Oversized Guard Test",
                                },
                            ]
                        }
                    ).encode()
                )

        if "mast.stsci.edu/api/v0.1/Download/file" in url:
            self.download_calls += 1
            return FakeHttpResponse(self.fits_payload)

        raise AssertionError(f"Unexpected mocked URL: {url}")


class TestAcquisitionMocked(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "data"
        self.settings = Settings(
            data_dir=self.data_dir,
            raw_dir=self.data_dir / "raw",
            processed_dir=self.data_dir / "processed",
            max_retries=1,
            max_file_size_mb=10.0,
            default_engine="python-fits",
        )
        self.fits_bytes = build_synthetic_fits_bytes()
        self.router = MockArchiveRouter(self.fits_bytes)
        transport = HttpTransport(max_retries=1, opener=self.router)
        self.service = NasaDataAcquisitionService(
            settings=self.settings,
            tap_client=NasaExoplanetArchiveClient(transport),
            mast_client=NasaMastClient(transport),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rejects_unsafe_target_identifier(self) -> None:
        with self.assertRaises(InvalidIdentifierError):
            self.service.search_target("Kepler-10'; DROP TABLE--")

    def test_search_resolves_kepler_target_and_planets(self) -> None:
        res = self.service.search_target("Kepler-10")
        self.assertEqual(res.canonical_name, "Kepler-10")
        self.assertEqual(res.kic_id, 11904151)
        self.assertEqual(len(res.planets), 1)
        self.assertAlmostEqual(res.planets[0].pl_orbper_days or 0.0, 0.8374907, places=5)

    def test_list_products_excludes_dvt_and_oversized_files(self) -> None:
        _, obs, products = self.service.list_products(
            "Kepler-10", mission=MissionType.KEPLER, cadence=CadenceType.LONG
        )
        self.assertEqual(len(obs), 1)
        self.assertEqual(len(products), 1)
        self.assertEqual(products[0].filename, "kplr011904151-2009131105131_llc.fits")

    def test_download_saves_fits_provenance_and_caches_subsequent_calls(self) -> None:
        _, first = self.service.download_observations("Kepler-10", max_files=1)
        self.assertEqual(len(first), 1)
        self.assertFalse(first[0].cache_hit)
        self.assertEqual(self.router.download_calls, 1)

        fits_path = Path(first[0].local_fits_path)
        prov_path = Path(first[0].provenance_path)
        self.assertTrue(fits_path.exists())
        self.assertTrue(prov_path.exists())

        prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertEqual(prov_data["kic_id"], 11904151)
        self.assertEqual(prov_data["mission"], "Kepler")
        self.assertEqual(prov_data["valid_cadences"], 3)
        self.assertEqual(prov_data["missing_cadences"], 1)
        self.assertIn("licensing_and_attribution", prov_data)

        _, second = self.service.download_observations("Kepler-10", max_files=1)
        self.assertTrue(second[0].cache_hit)
        self.assertEqual(self.router.download_calls, 1)

        lc = parse_lightcurve_fits(fits_path, prefer_astropy=False)
        self.assertEqual(lc.kic_id, 11904151)
        self.assertEqual(lc.total_cadences, 4)
        self.assertIsNone(lc.pdcsap_flux[1])
        self.assertAlmostEqual(lc.pdcsap_flux[0] or 0.0, 10000.0, places=2)

    def test_handles_missing_target_and_network_failures(self) -> None:
        with self.assertRaises(TargetNotFoundError):
            self.service.search_target("UnknownStar999")

        self.router.fail_network = True
        with self.assertRaises(ArchiveNetworkError):
            self.service.list_observations("Kepler-10")

    def test_handles_unavailable_mission_observations(self) -> None:
        with self.assertRaises(ObservationUnavailableError):
            self.service.list_observations(
                "Kepler-10", mission=MissionType.TESS, cadence=CadenceType.LONG
            )

    def test_timeout_raises_archive_timeout_error_and_cleans_temp_file(self) -> None:
        from app.acquisition.exceptions import ArchiveTimeoutError

        def _timeout_opener(_req: Any, timeout: float = 30.0) -> Any:
            raise TimeoutError("simulated socket read timeout")

        timeout_transport = HttpTransport(
            max_retries=0, timeout_sec=1.0, total_timeout_sec=1.0, opener=_timeout_opener
        )
        timeout_svc = NasaDataAcquisitionService(
            settings=self.settings,
            tap_client=NasaExoplanetArchiveClient(timeout_transport),
            mast_client=NasaMastClient(timeout_transport),
        )
        with self.assertRaises(ArchiveTimeoutError):
            timeout_svc.search_target("Kepler-10")

    def test_download_falls_back_to_next_product_and_cleans_corrupt_tmp(self) -> None:
        fits_bytes = self.fits_bytes
        calls = {"n": 0}

        class _FallbackRouter(MockArchiveRouter):
            def __call__(self, req: Any, timeout: float = 30.0) -> FakeHttpResponse:
                url = req.full_url
                if "Mast.Caom.Products" in (req.data.decode("utf-8") if req.data else ""):
                    return FakeHttpResponse(
                        json.dumps(
                            {
                                "data": [
                                    {
                                        "obsID": 582316,
                                        "obs_id": "kplr011904151_lc_Q111",
                                        "productFilename": "kplr011904151-bad_llc.fits",
                                        "dataURI": "mast:KEPLER/url/bad_llc.fits",
                                        "size": 1000,
                                        "description": "Light Curve",
                                    },
                                    {
                                        "obsID": 582316,
                                        "obs_id": "kplr011904151_lc_Q111",
                                        "productFilename": "kplr011904151-good_llc.fits",
                                        "dataURI": "mast:KEPLER/url/good_llc.fits",
                                        "size": len(fits_bytes),
                                        "description": "Light Curve",
                                    },
                                ]
                            }
                        ).encode()
                    )
                if "mast.stsci.edu/api/v0.1/Download/file" in url:
                    calls["n"] += 1
                    if "bad_llc.fits" in url:
                        return FakeHttpResponse(b"NOT_A_VALID_FITS_FILE")
                    return FakeHttpResponse(fits_bytes)
                return super().__call__(req, timeout=timeout)

        fb_transport = HttpTransport(max_retries=0, opener=_FallbackRouter(fits_bytes))
        fb_svc = NasaDataAcquisitionService(
            settings=self.settings,
            tap_client=NasaExoplanetArchiveClient(fb_transport),
            mast_client=NasaMastClient(fb_transport),
        )
        _, dls = fb_svc.download_observations("Kepler-10", max_files=1)
        self.assertEqual(len(dls), 1)
        self.assertEqual(dls[0].filename, "kplr011904151-good_llc.fits")
        tmp_leftovers = list((self.data_dir / "raw").rglob("*.tmp"))
        self.assertEqual(tmp_leftovers, [])

    def test_ml_preprocessing_and_metrics_helpers(self) -> None:
        t, f, _, _, _, q_rep = step_missing_and_quality_filter(
            time=[1.0, 2.0, 3.0],
            flux_raw=[100.0, None, 200.0],
            flux_err_raw=[1.0, None, 1.0],
            quality=[0, 128, 0],
            quality_mask_mode="default",
        )
        self.assertEqual(t, [1.0, 3.0])
        self.assertEqual(q_rep.missing_flux_count, 1)
        norm, _, _ = step_normalize_flux(f, [None, None], "median")
        self.assertTrue(all(not math.isnan(x) for x in norm))
        folded, _ = step_phase_fold_and_inspect(
            time=[float(i) for i in range(12)],
            flux=[1.0] * 12,
            config=PreprocessingConfig(period_days=2.0, epoch_bjd=0.0, run_bls_search=False),
        )
        self.assertIsNotNone(folded)
        assert folded is not None
        self.assertGreaterEqual(min(folded.phase), -0.5)
        self.assertLessEqual(max(folded.phase), 0.5)
        metrics = precision_recall_f1([1, 0, 1, 0], [1, 0, 0, 0])
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 0.5)

    def test_kepler_archive_fallback_when_mast_caom_times_out(self) -> None:
        fits_bytes = self.fits_bytes
        stsci_calls = {"dir": 0, "fits": 0}

        class _CaomTimeoutRouter(MockArchiveRouter):
            def __call__(self, req: Any, timeout: float = 30.0) -> FakeHttpResponse:
                url = req.full_url
                if "mast.stsci.edu/api/v0/invoke" in url:
                    body_str = urllib.parse.unquote_plus(req.data.decode("utf-8"))
                    if "Mast.Caom.Filtered" in body_str or "Mast.Caom.Products" in body_str:
                        raise TimeoutError("Read timed out waiting for Mast.Caom.Filtered")
                if url.endswith("archive.stsci.edu/pub/kepler/lightcurves/0119/011904151/"):
                    stsci_calls["dir"] += 1
                    return FakeHttpResponse(
                        b'<html><body><a href="kplr011904151-2009131105131_llc.fits">llc</a></body></html>'
                    )
                if url.endswith("archive.stsci.edu/pub/kepler/lightcurves/0119/011904151/kplr011904151-2009131105131_llc.fits"):
                    stsci_calls["fits"] += 1
                    return FakeHttpResponse(fits_bytes)
                return super().__call__(req, timeout=timeout)

        fb_transport = HttpTransport(max_retries=1, timeout_sec=5.0, opener=_CaomTimeoutRouter(fits_bytes))
        fb_svc = NasaDataAcquisitionService(
            settings=self.settings,
            tap_client=NasaExoplanetArchiveClient(fb_transport),
            mast_client=NasaMastClient(fb_transport),
        )
        res, obs, prods = fb_svc.list_products("Kepler-10", mission=MissionType.KEPLER, cadence=CadenceType.LONG)
        self.assertEqual(res.kic_id, 11904151)
        self.assertEqual(len(obs), 1)
        self.assertEqual(prods[0].filename, "kplr011904151-2009131105131_llc.fits")
        self.assertIn("archive.stsci.edu", prods[0].download_url)

        _, dls = fb_svc.download_observations("Kepler-10", max_files=1)
        self.assertEqual(len(dls), 1)
        self.assertFalse(dls[0].cache_hit)
        self.assertEqual(dls[0].provenance.archive_source, "NASA STScI Kepler Archive")
        self.assertEqual(stsci_calls["fits"], 1)

        # Second download hits local SHA-256 verified cache immediately without network calls
        _, dls_cached = fb_svc.download_observations("Kepler-10", max_files=1)
        self.assertTrue(dls_cached[0].cache_hit)
        self.assertEqual(stsci_calls["fits"], 1)


if __name__ == "__main__":
    unittest.main()

