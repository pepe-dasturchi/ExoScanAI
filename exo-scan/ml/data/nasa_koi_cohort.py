"""Reproducible NASA KOI catalog and multi-quarter real Kepler MAST light-curve cohort builder."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.acquisition import CadenceType, MissionType, NasaDataAcquisitionService
from app.acquisition.nasa_clients import HttpTransport, NasaExoplanetArchiveClient
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig
from app.preprocessing.pipeline import stitch_lightcurves
from ml.data.labeling import KoiRecord, map_koi_disposition_to_label
from ml.preprocessing.cnn_representations import (
    CANONICAL_CNN_PREPROCESSING_SPEC,
    LightCurveViewExample,
    build_cnn_lightcurve_views,
)


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_nasa_koi_catalog(
    *,
    limit_per_class: int | None = None,
    cache_path: Path | None = None,
    force_refresh: bool = False,
) -> list[KoiRecord]:
    """Fetch labeled CONFIRMED and FALSE POSITIVE KOIs from NASA Exoplanet Archive TAP.

    When `limit_per_class` is None, retrieves the entire labeled cumulative KOI catalog
    preserving the natural archive class distribution (~36% confirmed).
    """
    if cache_path and cache_path.exists() and not force_refresh:
        raw_rows = json.loads(cache_path.read_text(encoding="utf-8"))
        # If cache was created by a smaller capped query and full catalog is requested, refresh
        if limit_per_class is None and len(raw_rows) < 2000:
            raw_rows = None
    else:
        raw_rows = None

    if raw_rows is None:
        top_clause = f"top {int(limit_per_class)} " if limit_per_class else ""
        adql_template = (
            f"select {top_clause}"
            "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration,"
            "koi_depth,koi_model_snr,koi_impact,koi_ror,koi_dor,koi_steff,"
            "koi_slogg,koi_srad,koi_kepmag,ra,dec "
            "from cumulative "
            "where koi_disposition='{disp}' "
            "order by kepoi_name"
        )
        tap_client = NasaExoplanetArchiveClient(HttpTransport(timeout_sec=45.0))
        pos_rows = tap_client.query_tap(adql_template.format(disp="CONFIRMED"))
        neg_rows = tap_client.query_tap(adql_template.format(disp="FALSE POSITIVE"))
        raw_rows = pos_rows + neg_rows

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw_rows, indent=2), encoding="utf-8")

    records: list[KoiRecord] = []
    seen_kois: set[str] = set()
    for r in raw_rows:
        kepoi = str(r.get("kepoi_name") or "").strip()
        if not kepoi or kepoi in seen_kois:
            continue
        label = map_koi_disposition_to_label(r.get("koi_disposition"))
        if label is None:
            continue
        period = _opt_float(r.get("koi_period"))
        time0 = _opt_float(r.get("koi_time0bk"))
        duration = _opt_float(r.get("koi_duration"))
        depth = _opt_float(r.get("koi_depth"))
        snr = _opt_float(r.get("koi_model_snr"))
        if None in (period, time0, duration, depth, snr):
            continue
        seen_kois.add(kepoi)
        records.append(
            KoiRecord(
                kepoi_name=kepoi,
                kepid=int(r["kepid"]),
                koi_disposition=str(r["koi_disposition"]),
                label=label,
                koi_period=float(period),
                koi_time0bk=float(time0),
                koi_duration=float(duration),
                koi_depth=float(depth),
                koi_model_snr=float(snr),
                koi_impact=_opt_float(r.get("koi_impact")),
                koi_ror=_opt_float(r.get("koi_ror")),
                koi_dor=_opt_float(r.get("koi_dor")),
                koi_steff=_opt_float(r.get("koi_steff")),
                koi_slogg=_opt_float(r.get("koi_slogg")),
                koi_srad=_opt_float(r.get("koi_srad")),
                koi_kepmag=_opt_float(r.get("koi_kepmag")),
                ra_deg=_opt_float(r.get("ra")),
                dec_deg=_opt_float(r.get("dec")),
            )
        )
    records.sort(key=lambda rec: rec.kepoi_name)
    return records


def build_real_lightcurve_cnn_cohort(
    koi_records: list[KoiRecord],
    *,
    max_stars_per_class: int = 75,
    max_quarters_per_star: int = 2,
    view_length: int = 64,
    cache_path: Path | None = None,
    force_refresh: bool = False,
) -> list[LightCurveViewExample]:
    """Acquire and preprocess real multi-quarter Kepler light curves from MAST for CNN training.

    Samples across the SNR distribution (`koi_model_snr >= 10.0`, `0.5 <= P <= 20.0 d`)
    deterministically by KIC ID modulo stride rather than sorting only by highest SNR,
    avoiding hot-Jupiter-only bias.
    """
    if cache_path and cache_path.exists() and not force_refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_stars = len({int(item["kepid"]) for item in raw}) if raw else 0
        if cached_stars >= max_stars_per_class:
            return [LightCurveViewExample(**item) for item in raw]

    eligible = [
        rec
        for rec in sorted(koi_records, key=lambda r: r.kepoi_name)
        if 0.5 <= rec.koi_period <= 20.0 and rec.koi_model_snr >= 10.0
    ]

    pos_by_star: dict[int, list[KoiRecord]] = {}
    neg_by_star: dict[int, list[KoiRecord]] = {}
    for rec in eligible:
        bucket = pos_by_star if rec.label == 1 else neg_by_star
        bucket.setdefault(rec.kepid, []).append(rec)

    # Remove mixed-label stars from ambiguous ordering (keep consistent per host star)
    pos_keys = sorted(k for k in pos_by_star if k not in neg_by_star)
    neg_keys = sorted(k for k in neg_by_star if k not in pos_by_star)

    def _evenly_sample(keys: list[int], count: int) -> list[int]:
        if len(keys) <= count:
            return keys
        step = len(keys) / float(count)
        return [keys[int(i * step)] for i in range(count)]

    chosen_pos = _evenly_sample(pos_keys, max_stars_per_class)
    chosen_neg = _evenly_sample(neg_keys, max_stars_per_class)

    selected_kois: list[KoiRecord] = []
    for k in chosen_pos:
        selected_kois.extend(pos_by_star[k][:2])
    for k in chosen_neg:
        selected_kois.extend(neg_by_star[k][:2])

    unique_kepids = sorted({r.kepid for r in selected_kois})
    acq = NasaDataAcquisitionService()
    fits_by_kepid: dict[int, list[Path]] = {}

    def _download_star(kepid: int) -> tuple[int, list[Path]]:
        try:
            _, downloads = acq.download_observations(
                f"KIC {kepid}",
                mission=MissionType.KEPLER,
                cadence=CadenceType.LONG,
                max_files=max(1, max_quarters_per_star),
            )
            return kepid, [Path(d.local_fits_path) for d in downloads]
        except Exception:
            return kepid, []

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_download_star, k) for k in unique_kepids]
        for fut in as_completed(futures):
            kepid, paths = fut.result()
            if paths:
                fits_by_kepid[kepid] = paths

    preprocessor = PhotometricPreprocessor()
    examples: list[LightCurveViewExample] = []

    for rec in selected_kois:
        paths = fits_by_kepid.get(rec.kepid)
        if not paths:
            continue
        try:
            cfg = PreprocessingConfig(
                flux_channel=CANONICAL_CNN_PREPROCESSING_SPEC["flux_channel"],
                quality_mask_mode=CANONICAL_CNN_PREPROCESSING_SPEC["quality_mask_mode"],
                normalization_mode=CANONICAL_CNN_PREPROCESSING_SPEC["normalization_mode"],
                sigma_upper=float(CANONICAL_CNN_PREPROCESSING_SPEC["sigma_upper"]),
                sigma_lower=float(CANONICAL_CNN_PREPROCESSING_SPEC["sigma_lower"]),
                protect_coherent_dips=bool(CANONICAL_CNN_PREPROCESSING_SPEC["protect_coherent_dips"]),
                detrend_method=CANONICAL_CNN_PREPROCESSING_SPEC["detrend_method"],
                detrend_window_cadences=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_window_cadences"]),
                detrend_window_hours=float(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_window_hours"]),
                detrend_polyorder=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_polyorder"]),
                detrend_iterations=int(CANONICAL_CNN_PREPROCESSING_SPEC["detrend_iterations"]),
                period_days=rec.koi_period,
                epoch_bjd=rec.koi_time0bk,
                transit_duration_hours=rec.koi_duration,
                run_bls_search=False,
            )
            lcs = [acq.load_lightcurve(p) for p in paths]
            stitched = stitch_lightcurves(lcs)
            prep = preprocessor.run_on_lightcurve(
                stitched,
                source_fits_path=paths[0],
                config=cfg,
                save_outputs=False,
            )
            channels = build_cnn_lightcurve_views(
                time=prep.processed_time,
                detrended_flux=prep.processed_flux,
                period_days=rec.koi_period,
                epoch_bkjd=rec.koi_time0bk,
                duration_hours=rec.koi_duration,
                view_length=view_length,
            )
            feat_dict = rec.to_feature_dict()
            feat_dict["duty_cycle"] = rec.duty_cycle
            examples.append(
                LightCurveViewExample(
                    kepoi_name=rec.kepoi_name,
                    kepid=rec.kepid,
                    label=rec.label,
                    source_fits="+".join(p.name for p in paths),
                    channels=channels,
                    tabular_features=feat_dict,
                )
            )
        except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "CNN example skipped for %s (KIC %s): %s", rec.kepoi_name, rec.kepid, exc
                    )
                    continue

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                [
                    {
                        "kepoi_name": ex.kepoi_name,
                        "kepid": ex.kepid,
                        "label": ex.label,
                        "source_fits": ex.source_fits,
                        "channels": ex.channels,
                        "tabular_features": ex.tabular_features,
                    }
                    for ex in examples
                ]
            ),
            encoding="utf-8",
        )
    return examples
