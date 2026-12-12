"""Independent TESS TOI catalog and MAST light-curve evaluation cohort builder."""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.acquisition import CadenceType, MissionType, NasaDataAcquisitionService
from app.acquisition.nasa_clients import HttpTransport, NasaExoplanetArchiveClient
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig
from ml.data.labeling import BLS_PHOTOMETRIC_FEATURES, KoiRecord, map_toi_disposition_to_label
from ml.preprocessing.cnn_representations import (
    CANONICAL_CNN_PREPROCESSING_SPEC,
    LightCurveViewExample,
    build_cnn_lightcurve_views,
)


@dataclass(slots=True)
class ToiRecord:
    """Single TESS Object of Interest mapped onto cross-mission BLS/photometric observables."""

    toi: str
    tid: int
    tfopwg_disp: str
    label: int
    koi_period: float
    koi_time0btjd: float
    koi_duration: float
    koi_depth: float
    koi_ror: float | None
    koi_dor: float | None
    koi_steff: float | None
    koi_slogg: float | None
    koi_srad: float | None
    st_tmag: float | None
    ra_deg: float | None
    dec_deg: float | None

    @property
    def duty_cycle(self) -> float | None:
        if self.koi_period <= 0 or self.koi_duration <= 0:
            return None
        return (self.koi_duration / 24.0) / self.koi_period

    def to_bls_feature_dict(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in BLS_PHOTOMETRIC_FEATURES}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _compute_kepler3_dor(
    period_days: float, st_slogg: float | None, st_srad: float | None
) -> float | None:
    """Compute physical scaled semi-major axis (a/R*) via Kepler's Third Law & surface gravity."""
    if period_days <= 0 or st_slogg is None or st_srad is None or st_srad <= 0:
        return None
    # g = 10^logg [cm/s^2] -> m/s^2 = 0.01 * 10^logg; R* = st_srad * 6.957e8 m
    # From Kepler's 3rd Law: (a/R*)^3 = G * M* * P^2 / (4 pi^2 R*^3) = g * P^2 / (4 pi^2 R*)
    g_si = 0.01 * (10.0 ** st_slogg)
    p_sec = period_days * 86400.0
    r_m = st_srad * 6.957e8
    val = (g_si * (p_sec ** 2)) / (4.0 * (math.pi ** 2) * r_m)
    if val <= 0:
        return None
    return round(val ** (1.0 / 3.0), 4)


def fetch_nasa_tess_toi_cohort(
    *,
    kepler_records: list[KoiRecord] | None = None,
    cache_path: Path | None = None,
    force_refresh: bool = False,
) -> tuple[list[ToiRecord], dict[str, int]]:
    """Fetch labeled TESS TOIs (CP/KP vs FP/FA) and remove any Kepler sky overlap."""
    if cache_path and cache_path.exists() and not force_refresh:
        raw_rows = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        adql = (
            "select toi,tid,ra,dec,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandurh,"
            "pl_trandep,st_teff,st_rad,st_logg,st_tmag "
            "from toi "
            "where tfopwg_disp in ('CP','KP','FP','FA') "
            "order by toi"
        )
        tap_client = NasaExoplanetArchiveClient(HttpTransport(timeout_sec=45.0))
        raw_rows = tap_client.query_tap(adql)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw_rows, indent=2), encoding="utf-8")

    kepler_coords: list[tuple[float, float]] = []
    if kepler_records:
        seen_k_stars: set[int] = set()
        for kr in kepler_records:
            if kr.kepid not in seen_k_stars and kr.ra_deg is not None and kr.dec_deg is not None:
                seen_k_stars.add(kr.kepid)
                kepler_coords.append((kr.ra_deg, kr.dec_deg))

    records: list[ToiRecord] = []
    seen_tois: set[str] = set()
    kepler_overlap_excluded = 0

    for row in raw_rows:
        toi_name = str(row.get("toi") or "").strip()
        if not toi_name or toi_name in seen_tois:
            continue
        label = map_toi_disposition_to_label(row.get("tfopwg_disp"))
        if label is None:
            continue
        period = _opt_float(row.get("pl_orbper"))
        epoch = _opt_float(row.get("pl_tranmid"))
        dur_h = _opt_float(row.get("pl_trandurh"))
        depth_ppm = _opt_float(row.get("pl_trandep"))
        if None in (period, dur_h, depth_ppm) or period <= 0 or dur_h <= 0 or depth_ppm <= 0:
            continue

        ra = _opt_float(row.get("ra"))
        dec = _opt_float(row.get("dec"))
        # Spatial cross-match guard against Kepler KOI host coordinates (< 0.01 deg ~ 36 arcsec)
        if ra is not None and dec is not None and kepler_coords:
            cos_dec = max(0.1, math.cos(math.radians(dec)))
            if any(
                abs(dec - kdec) < 0.01 and abs(ra - kra) * cos_dec < 0.01
                for kra, kdec in kepler_coords
            ):
                kepler_overlap_excluded += 1
                continue

        steff = _opt_float(row.get("st_teff"))
        slogg = _opt_float(row.get("st_logg"))
        srad = _opt_float(row.get("st_rad"))
        ror = round(math.sqrt(depth_ppm / 1e6), 6) if depth_ppm > 0 else None
        dor = _compute_kepler3_dor(period, slogg, srad)

        seen_tois.add(toi_name)
        records.append(
            ToiRecord(
                toi=toi_name,
                tid=int(row["tid"]),
                tfopwg_disp=str(row["tfopwg_disp"]).strip().upper(),
                label=label,
                koi_period=period,
                koi_time0btjd=(epoch - 2457000.0) if (epoch and epoch > 2400000.0) else (epoch or 0.0),
                koi_duration=dur_h,
                koi_depth=depth_ppm,
                koi_ror=ror,
                koi_dor=dor,
                koi_steff=steff,
                koi_slogg=slogg,
                koi_srad=srad,
                st_tmag=_opt_float(row.get("st_tmag")),
                ra_deg=ra,
                dec_deg=dec,
            )
        )

    stats = {
        "total_clean_tois": len(records),
        "kepler_spatial_overlap_excluded": kepler_overlap_excluded,
        "cp_count": sum(1 for r in records if r.tfopwg_disp == "CP"),
        "kp_count": sum(1 for r in records if r.tfopwg_disp == "KP"),
        "fp_count": sum(1 for r in records if r.tfopwg_disp == "FP"),
        "fa_count": sum(1 for r in records if r.tfopwg_disp == "FA"),
    }
    return records, stats


def build_real_tess_lightcurve_cohort(
    toi_records: list[ToiRecord],
    *,
    max_stars_per_class: int = 12,
    view_length: int = 64,
    cache_path: Path | None = None,
    force_refresh: bool = False,
) -> list[LightCurveViewExample]:
    """Download real MAST TESS light curves for a balanced TOI evaluation subset."""
    if cache_path and cache_path.exists() and not force_refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_stars = len({int(item["kepid"]) for item in raw}) if raw else 0
        if cached_stars >= max_stars_per_class:
            return [LightCurveViewExample(**item) for item in raw]

    eligible = [
        r for r in toi_records
        if 0.5 <= r.koi_period <= 12.0 and r.koi_time0btjd > 0 and r.koi_depth >= 500.0
    ]
    cp_by_tid: dict[int, ToiRecord] = {}
    fp_by_tid: dict[int, ToiRecord] = {}
    for rec in eligible:
        if rec.tfopwg_disp == "CP" and rec.tid not in cp_by_tid:
            cp_by_tid[rec.tid] = rec
        elif rec.tfopwg_disp in {"FP", "FA"} and rec.tid not in fp_by_tid:
            fp_by_tid[rec.tid] = rec

    cp_keys = sorted(k for k in cp_by_tid if k not in fp_by_tid)[:max_stars_per_class]
    fp_keys = sorted(k for k in fp_by_tid if k not in cp_by_tid)[:max_stars_per_class]
    selected = [cp_by_tid[k] for k in cp_keys] + [fp_by_tid[k] for k in fp_keys]

    acq = NasaDataAcquisitionService()
    fits_by_tid: dict[int, Path] = {}

    def _download_one(tid: int) -> tuple[int, Path | None]:
        try:
            _, downloads = acq.download_observations(
                f"TIC {tid}",
                mission=MissionType.TESS,
                cadence=CadenceType.ANY,
                max_files=1,
            )
            if downloads:
                return tid, Path(downloads[0].local_fits_path)
        except Exception:
            return tid, None
        return tid, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_download_one, r.tid) for r in selected]
        for fut in as_completed(futs):
            tid, path = fut.result()
            if path is not None:
                fits_by_tid[tid] = path

    prep_runner = PhotometricPreprocessor()
    examples: list[LightCurveViewExample] = []
    for rec in selected:
        fpath = fits_by_tid.get(rec.tid)
        if fpath is None:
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
                epoch_bjd=rec.koi_time0btjd,
                transit_duration_hours=rec.koi_duration,
                run_bls_search=False,
            )
            prep = prep_runner.run_on_fits(fpath, config=cfg, save_outputs=False)
            channels = build_cnn_lightcurve_views(
                time=prep.processed_time,
                detrended_flux=prep.processed_flux,
                period_days=rec.koi_period,
                epoch_bkjd=rec.koi_time0btjd,
                duration_hours=rec.koi_duration,
                view_length=view_length,
            )
            examples.append(
                LightCurveViewExample(
                    kepoi_name=f"TOI-{rec.toi}",
                    kepid=rec.tid,
                    label=rec.label,
                    source_fits=fpath.name,
                    channels=channels,
                    tabular_features=rec.to_bls_feature_dict(),
                )
            )
        except Exception:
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
