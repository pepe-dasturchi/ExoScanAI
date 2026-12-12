"""High-level NASA Astronomical Data Acquisition Service with caching and provenance."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.acquisition.cache import ObservationCache, compute_sha256, safe_resolve_within
from app.acquisition.exceptions import (
    ArchiveNetworkError,
    DataValidationError,
    ExoScanAcquisitionError,
    FileSizeLimitExceededError,
    ObservationUnavailableError,
)
from app.acquisition.fits_parser import parse_lightcurve_fits
from app.acquisition.models import (
    CadenceType,
    DownloadedObservation,
    LightCurveData,
    MissionType,
    ObservationSummary,
    ProductFile,
    ProvenanceRecord,
    TargetResolution,
)
from app.acquisition.nasa_clients import (
    HttpTransport,
    NasaExoplanetArchiveClient,
    NasaMastClient,
    resolve_target_combined,
)
from app.config import Settings, get_settings


class NasaDataAcquisitionService:
    """Reusable NASA MAST + Exoplanet Archive acquisition pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        tap_client: NasaExoplanetArchiveClient | None = None,
        mast_client: NasaMastClient | None = None,
        cache: ObservationCache | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        transport = HttpTransport(
            timeout_sec=self.settings.http_timeout_sec,
            max_retries=self.settings.max_retries,
            user_agent=self.settings.user_agent,
        )
        self.tap_client = tap_client or NasaExoplanetArchiveClient(transport)
        self.mast_client = mast_client or NasaMastClient(transport)
        self.cache = cache or ObservationCache(
            raw_dir=self.settings.raw_dir,
            ttl_hours=self.settings.cache_ttl_hours,
        )

    def load_seed_targets(self) -> list[dict[str, Any]]:
        if not self.settings.seed_targets_path.exists():
            return []
        return json.loads(self.settings.seed_targets_path.read_text(encoding="utf-8"))

    def search_target(self, identifier: str) -> TargetResolution:
        return resolve_target_combined(identifier, self.tap_client, self.mast_client)

    def list_observations(
        self,
        identifier: str,
        *,
        mission: MissionType = MissionType.KEPLER,
        cadence: CadenceType = CadenceType.LONG,
    ) -> tuple[TargetResolution, list[ObservationSummary]]:
        resolution = self.search_target(identifier)
        max_bytes = int(self.settings.max_file_size_mb * 1024 * 1024)
        try:
            observations = self.mast_client.search_observations(
                resolution, mission=mission, cadence=cadence
            )
        except ArchiveNetworkError:
            if (
                mission == MissionType.KEPLER
                and resolution.kic_id is not None
                and hasattr(self.mast_client, "list_kepler_archive_products")
            ):
                observations, _ = self.mast_client.list_kepler_archive_products(
                    resolution, cadence=cadence, max_file_size_bytes=max_bytes
                )
            else:
                raise
        if not observations:
            raise ObservationUnavailableError(
                f"No {mission.value} ({cadence.value} cadence) observations found for "
                f"{resolution.canonical_name}."
            )
        return resolution, observations

    def _prioritize_observations(
        self, observations: list[ObservationSummary], mission: MissionType
    ) -> list[ObservationSummary]:
        def _rank(obs: ObservationSummary) -> tuple[int, int, str]:
            prov = obs.provenance_name.upper()
            if mission == MissionType.TESS:
                is_primary = 0 if prov == "TESS" else (1 if "SPOC" in prov else 2)
            elif mission == MissionType.KEPLER:
                is_primary = 0 if prov == "KEPLER" else 1
            else:
                is_primary = 0
            sector = obs.quarter_or_sector if obs.quarter_or_sector is not None else 999999
            return (is_primary, sector, obs.obs_id)

        return sorted(observations, key=_rank)

    def _fetch_products_with_fallback(
        self,
        resolution: TargetResolution,
        *,
        mission: MissionType,
        cadence: CadenceType,
        max_observations: int,
        max_bytes: int,
    ) -> tuple[list[ObservationSummary], list[ProductFile]]:
        observations: list[ObservationSummary] = []
        products: list[ProductFile] = []
        primary_exc: Exception | None = None

        try:
            observations = self.mast_client.search_observations(
                resolution, mission=mission, cadence=cadence
            )
            prioritized = self._prioritize_observations(observations, mission)[: max(1, max_observations)]
            for obs in prioritized:
                products.extend(
                    self.mast_client.list_lightcurve_products(
                        obs, cadence=cadence, max_file_size_bytes=max_bytes
                    )
                )
        except ArchiveNetworkError as exc:
            primary_exc = exc

        if (
            not products
            and mission == MissionType.KEPLER
            and resolution.kic_id is not None
            and hasattr(self.mast_client, "list_kepler_archive_products")
        ):
            try:
                fb_obs, fb_prods = self.mast_client.list_kepler_archive_products(
                    resolution, cadence=cadence, max_file_size_bytes=max_bytes
                )
                if fb_prods:
                    return fb_obs, fb_prods
            except ArchiveNetworkError as fb_exc:
                if primary_exc is None:
                    primary_exc = fb_exc

        if primary_exc is not None and not products:
            raise primary_exc
        return observations, products

    def list_products(
        self,
        identifier: str,
        *,
        mission: MissionType = MissionType.KEPLER,
        cadence: CadenceType = CadenceType.LONG,
        max_observations: int = 12,
    ) -> tuple[TargetResolution, list[ObservationSummary], list[ProductFile]]:
        resolution = self.search_target(identifier)
        max_bytes = int(self.settings.max_file_size_mb * 1024 * 1024)
        observations, products = self._fetch_products_with_fallback(
            resolution,
            mission=mission,
            cadence=cadence,
            max_observations=max_observations,
            max_bytes=max_bytes,
        )
        if not observations and not products:
            raise ObservationUnavailableError(
                f"No {mission.value} ({cadence.value} cadence) observations found for "
                f"{resolution.canonical_name}."
            )
        if not products:
            raise ObservationUnavailableError(
                f"No downloadable light curve FITS products within "
                f"{self.settings.max_file_size_mb:.1f} MB limit for {resolution.canonical_name}."
            )
        return resolution, observations, products

    def download_observations(
        self,
        identifier: str,
        *,
        mission: MissionType = MissionType.KEPLER,
        cadence: CadenceType = CadenceType.LONG,
        max_files: int = 1,
        force_refresh: bool = False,
        product_filename: str | None = None,
    ) -> tuple[TargetResolution, list[DownloadedObservation]]:
        if max_files < 1 or max_files > 20:
            raise DataValidationError("max_files must be between 1 and 20 to avoid bulk downloads")
        if product_filename and ("/" in product_filename or "\\" in product_filename or ".." in product_filename):
            raise DataValidationError("product_filename must not contain path separators or traversal segments")

        resolution = self.search_target(identifier)

        if not force_refresh:
            cached_entries = self.cache.list_cached_for_target(
                mission.value,
                resolution.target_slug,
                cadence=cadence.value,
                product_filename=product_filename,
            )
            if len(cached_entries) >= max_files or (product_filename and cached_entries):
                cached_results: list[DownloadedObservation] = []
                for item in cached_entries[:max_files]:
                    prov_dict = dict(item["provenance"])
                    prov_dict["cache_hit"] = True
                    cached_results.append(
                        DownloadedObservation(
                            filename=str(item["filename"]),
                            local_fits_path=str(item["fits_path"]),
                            provenance_path=str(item["provenance_path"]),
                            cache_hit=True,
                            provenance=ProvenanceRecord(**prov_dict),
                        )
                    )
                if cached_results:
                    return resolution, cached_results

        max_bytes = int(self.settings.max_file_size_mb * 1024 * 1024)
        obs_cap = 24 if product_filename else max(6, max_files * 3)
        observations, candidate_products = self._fetch_products_with_fallback(
            resolution,
            mission=mission,
            cadence=cadence,
            max_observations=obs_cap,
            max_bytes=max_bytes,
        )
        if not observations and not candidate_products:
            raise ObservationUnavailableError(
                f"No {mission.value} ({cadence.value} cadence) observations found for "
                f"{resolution.canonical_name}."
            )

        target_dir = self.cache.target_dir(mission.value, resolution.target_slug)
        results: list[DownloadedObservation] = []
        last_download_error: Exception | None = None

        if product_filename:
            selected_products = [p for p in candidate_products if p.filename == product_filename]
            if not selected_products:
                raise ObservationUnavailableError(
                    f"Requested product {product_filename!r} not found for {resolution.canonical_name}"
                )
        else:
            if not candidate_products:
                raise ObservationUnavailableError(
                    f"No downloadable light curve FITS products within "
                    f"{self.settings.max_file_size_mb:.1f} MB limit for {resolution.canonical_name}."
                )
            selected_products = candidate_products

        for product in selected_products:
            if len(results) >= max_files:
                break
            cache_key = f"{mission.value}:{product.obsid}:{product.filename}"
            if not force_refresh:
                cached = self.cache.lookup(cache_key)
                if cached is not None:
                    prov_dict = json.loads(
                        cached["provenance_path"].read_text(encoding="utf-8")
                    )
                    prov_dict["cache_hit"] = True
                    prov = ProvenanceRecord(**prov_dict)
                    results.append(
                        DownloadedObservation(
                            filename=product.filename,
                            local_fits_path=str(cached["fits_path"]),
                            provenance_path=str(cached["provenance_path"]),
                            cache_hit=True,
                            provenance=prov,
                        )
                    )
                    continue

            safe_name = Path(product.filename).name
            fits_path = safe_resolve_within(target_dir, safe_name)
            prov_path = safe_resolve_within(target_dir, f"{safe_name}.provenance.json")
            tmp_fits = fits_path.with_suffix(".fits.tmp")

            try:
                raw_bytes = self.mast_client.download_product_bytes(
                    product, max_file_size_bytes=max_bytes
                )
                if not raw_bytes.startswith(b"SIMPLE"):
                    raise DataValidationError(
                        f"Downloaded payload for {safe_name} failed FITS magic header check"
                    )

                tmp_fits.write_bytes(raw_bytes)
                tmp_fits.replace(fits_path)

                lc = parse_lightcurve_fits(
                    fits_path, prefer_astropy=(self.settings.default_engine != "python-fits")
                )
                sha256 = compute_sha256(fits_path)
                archive_source = (
                    "NASA STScI Kepler Archive"
                    if "archive.stsci.edu" in product.download_url
                    else "NASA MAST CAOM"
                )

                provenance = ProvenanceRecord(
                    schema_version="1.0",
                    query_identifier=resolution.query_identifier,
                    canonical_name=resolution.canonical_name,
                    kic_id=resolution.kic_id,
                    tic_id=resolution.tic_id,
                    mast_target_name=resolution.mast_target_name,
                    ra_deg=resolution.ra_deg,
                    dec_deg=resolution.dec_deg,
                    mission=product.mission,
                    obsid=product.obsid,
                    obs_id=product.obs_id,
                    filename=safe_name,
                    cadence_type=product.cadence_type,
                    quarter_or_sector=lc.quarter_or_sector or product.quarter_or_sector,
                    t_min_mjd=product.t_min_mjd,
                    t_max_mjd=product.t_max_mjd,
                    t_exptime_sec=product.t_exptime_sec,
                    date_obs_utc=lc.date_obs_utc,
                    date_end_utc=lc.date_end_utc,
                    bjd_ref=lc.bjd_ref,
                    total_cadences=lc.total_cadences,
                    valid_cadences=lc.valid_cadences,
                    missing_cadences=lc.missing_cadences,
                    archive_source=archive_source,
                    provenance_name=product.provenance_name,
                    project=product.project,
                    instrument_name=product.instrument_name,
                    mast_uri=product.data_uri,
                    source_url=product.download_url,
                    local_fits_path=str(fits_path),
                    sha256=sha256,
                    file_size_bytes=len(raw_bytes),
                    downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
                    cache_hit=False,
                    parser_engine=lc.parser_engine,
                    fits_headers={
                        "OBJECT": lc.primary_headers.get("OBJECT"),
                        "KEPLERID": lc.primary_headers.get("KEPLERID"),
                        "QUARTER": lc.primary_headers.get("QUARTER"),
                        "TELESCOP": lc.primary_headers.get("TELESCOP"),
                        "INSTRUME": lc.primary_headers.get("INSTRUME"),
                        "ORIGIN": lc.primary_headers.get("ORIGIN"),
                        "CREATOR": lc.primary_headers.get("CREATOR"),
                        "TIMEREF": lc.lightcurve_headers.get("TIMEREF"),
                        "TIMESYS": lc.lightcurve_headers.get("TIMESYS"),
                    },
                )
                prov_path.write_text(
                    json.dumps(provenance.to_dict(), indent=2), encoding="utf-8"
                )
                self.cache.register(
                    cache_key=cache_key,
                    fits_path=fits_path,
                    provenance_path=prov_path,
                    sha256=sha256,
                    obs_id=product.obs_id,
                    mission=product.mission,
                )

                results.append(
                    DownloadedObservation(
                        filename=safe_name,
                        local_fits_path=str(fits_path),
                        provenance_path=str(prov_path),
                        cache_hit=False,
                        provenance=provenance,
                    )
                )
            except (
                ArchiveNetworkError,
                DataValidationError,
                FileSizeLimitExceededError,
                ObservationUnavailableError,
            ) as exc:
                last_download_error = exc
                if fits_path.exists() and not prov_path.exists():
                    fits_path.unlink(missing_ok=True)
                if product_filename:
                    raise
            finally:
                if tmp_fits.exists():
                    tmp_fits.unlink(missing_ok=True)

        if not results:
            if last_download_error is not None:
                raise last_download_error
            raise ObservationUnavailableError(
                f"No downloadable light-curve FITS products succeeded for {resolution.canonical_name}."
            )

        return resolution, results

    def load_lightcurve(self, fits_path: Path) -> LightCurveData:
        resolved = fits_path.resolve()
        raw_root = self.settings.raw_dir.resolve()
        if not resolved.is_relative_to(raw_root):
                    raise DataValidationError("FITS path must reside inside the configured data/raw directory")
        return parse_lightcurve_fits(
            resolved, prefer_astropy=(self.settings.default_engine != "python-fits")
        )
