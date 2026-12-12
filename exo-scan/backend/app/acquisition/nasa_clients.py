"""Official NASA Exoplanet Archive TAP and NASA MAST archive clients."""

from __future__ import annotations

import importlib.util
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.acquisition.exceptions import (
    ArchiveNetworkError,
    ArchiveTimeoutError,
    FileSizeLimitExceededError,
    InvalidIdentifierError,
    ObservationUnavailableError,
    TargetNotFoundError,
)
from app.acquisition.models import (
    CadenceType,
    MissionType,
    ObservationSummary,
    PlanetSummary,
    ProductFile,
    TargetResolution,
)

EXOPLANET_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"
MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"

ALLOWED_DOWNLOAD_HOSTS = {
    "mast.stsci.edu",
    "archive.stsci.edu",
    "exoplanetarchive.ipac.caltech.edu",
}

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9\s\+\-\._]{2,64}$")
_KIC_RE = re.compile(r"^(?:KIC|KPLR)\s*0*(\d{1,9})$", re.IGNORECASE)
_TIC_RE = re.compile(r"^TIC\s*0*(\d{1,12})$", re.IGNORECASE)
_TOI_RE = re.compile(r"^TOI\s*[- ]?0*(\d{1,5})(?:\.\d{1,2})?$", re.IGNORECASE)
_KOI_RE = re.compile(r"^(?:KOI|K)\s*[- ]?0*(\d{1,5})(?:\.\d{1,2})?$", re.IGNORECASE)
_QUARTER_RE = re.compile(r"-(\d{13})_(?:llc|slc)\.fits$", re.IGNORECASE)


def validate_identifier(identifier: str) -> str:
    """Validate and normalize an astronomical target identifier."""
    cleaned = " ".join(identifier.strip().split())
    if not cleaned or not _IDENTIFIER_RE.match(cleaned):
        raise InvalidIdentifierError(
            f"Invalid astronomical identifier {identifier!r}. "
            "Use standard designations like 'Kepler-10', 'KIC 11904151', 'TIC 142276270', or 'KOI-72'."
        )
    return cleaned


def _escape_adql_literal(value: str) -> str:
    return value.replace("'", "''")


def _parse_quarter_from_filename(filename: str) -> int | None:
    """Extract TESS sector (-s0041-) or quarter index from MAST obs_id/FITS filename."""
    match = re.search(r"[-_]s(\d{4})(?:-|_|$)", filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _is_lightkurve_available() -> bool:
    return importlib.util.find_spec("lightkurve") is not None


class HttpTransport:
    """Minimal resilient HTTP transport with retries and host validation."""

    def __init__(
        self,
        *,
        timeout_sec: float = 30.0,
        total_timeout_sec: float | None = None,
        max_retries: int = 3,
        user_agent: str = "EXO-SCAN/0.1 (NASA-MAST-Kepler-Pipeline)",
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.total_timeout_sec = (
            float(total_timeout_sec)
            if total_timeout_sec is not None
            else max(timeout_sec * 1.8, timeout_sec + 10.0)
        )
        self.max_retries = max_retries
        self.user_agent = user_agent
        self._opener = opener or urllib.request.urlopen

    def request_bytes(
        self,
        url: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        max_bytes: int | None = None,
        timeout_override_sec: float | None = None,
        max_retries_override: int | None = None,
    ) -> bytes:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in ALLOWED_DOWNLOAD_HOSTS:
            raise ArchiveNetworkError(f"Blocked non-allowlisted archive URL: {url}")

        req_headers = {"User-Agent": self.user_agent}
        if headers:
            req_headers.update(headers)

        req = urllib.request.Request(url, data=data, headers=req_headers)
        last_exc: Exception | None = None
        effective_timeout = (
            min(self.timeout_sec, float(timeout_override_sec))
            if timeout_override_sec is not None
            else self.timeout_sec
        )
        effective_total = (
            min(self.total_timeout_sec, max(effective_timeout + 1.0, float(timeout_override_sec) * 1.25))
            if timeout_override_sec is not None
            else self.total_timeout_sec
        )
        deadline = time.monotonic() + max(0.5, effective_total)

        attempts = max(1, self.max_retries if max_retries_override is None else max_retries_override)
        for attempt in range(attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0.1:
                raise ArchiveTimeoutError(
                    f"Request to {parsed.hostname} exceeded overall {effective_total:.1f}s timeout."
                )
            per_attempt_timeout = max(0.5, min(effective_timeout, remaining))
            try:
                with self._opener(req, timeout=per_attempt_timeout) as resp:
                    content_length = None
                    if hasattr(resp, "headers") and resp.headers:
                        raw_len = resp.headers.get("Content-Length")
                        if raw_len and raw_len.isdigit():
                            content_length = int(raw_len)
                    if max_bytes is not None and content_length is not None and content_length > max_bytes:
                        raise FileSizeLimitExceededError(
                            f"Remote file ({content_length} bytes) exceeds limit ({max_bytes} bytes)"
                        )
                    payload = resp.read() if max_bytes is None else resp.read(max_bytes + 1)
                    if max_bytes is not None and len(payload) > max_bytes:
                        raise FileSizeLimitExceededError(
                            f"Downloaded payload exceeds max allowed size ({max_bytes} bytes)"
                        )
                    return payload
            except FileSizeLimitExceededError:
                raise
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 504 and attempt + 1 >= attempts:
                    raise ArchiveTimeoutError(
                        f"Archive gateway timeout (504) from {parsed.hostname}: {exc.reason}"
                    ) from exc
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                    backoff = min(0.6 * (2**attempt), max(0.05, deadline - time.monotonic() - 0.5))
                    if backoff > 0:
                        time.sleep(backoff)
                    continue
                raise ArchiveNetworkError(
                    f"Archive HTTP error {exc.code} from {parsed.hostname}: {exc.reason}"
                ) from exc
            except (TimeoutError, socket.timeout) as exc:
                last_exc = exc
                if attempt + 1 < attempts and (deadline - time.monotonic()) > 1.0:
                    time.sleep(min(0.6 * (2**attempt), max(0.05, deadline - time.monotonic() - 0.5)))
                    continue
                raise ArchiveTimeoutError(
                    f"Timed out contacting {parsed.hostname} after {self.timeout_sec:.1f}s: {exc}"
                ) from exc
            except urllib.error.URLError as exc:
                last_exc = exc
                is_timeout = isinstance(exc.reason, (TimeoutError, socket.timeout)) or "timed out" in str(exc.reason).lower()
                if attempt + 1 < attempts and (deadline - time.monotonic()) > 1.0:
                    time.sleep(min(0.6 * (2**attempt), max(0.05, deadline - time.monotonic() - 0.5)))
                    continue
                if is_timeout:
                    raise ArchiveTimeoutError(
                        f"Timed out contacting {parsed.hostname}: {exc.reason}"
                    ) from exc
                raise ArchiveNetworkError(
                    f"Network failure contacting {parsed.hostname}: {exc}"
                ) from exc
            except OSError as exc:
                last_exc = exc
                if attempt + 1 < attempts and (deadline - time.monotonic()) > 1.0:
                    time.sleep(min(0.6 * (2**attempt), max(0.05, deadline - time.monotonic() - 0.5)))
                    continue
                raise ArchiveNetworkError(
                    f"Network failure contacting {parsed.hostname}: {exc}"
                ) from exc

        raise ArchiveNetworkError(f"Archive request failed: {last_exc}")


class NasaExoplanetArchiveClient:
    """Client for the NASA Exoplanet Archive TAP service."""

    def __init__(self, transport: HttpTransport) -> None:
        self.transport = transport

    def query_tap(self, adql: str) -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({"query": adql, "format": "json"})
        raw = self.transport.request_bytes(f"{EXOPLANET_TAP_URL}?{params}")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArchiveNetworkError(f"Invalid JSON from Exoplanet Archive TAP: {exc}") from exc
        if not isinstance(decoded, list):
            raise ArchiveNetworkError("Unexpected TAP response payload shape")
        return decoded

    def resolve_kepler_identifiers(self, identifier: str) -> dict[str, Any]:
        """Resolve Kepler planet/host/KOI/KIC to KIC ID and canonical stellar/planet info."""
        cleaned = validate_identifier(identifier)
        kic_match = _KIC_RE.match(cleaned)
        koi_match = _KOI_RE.match(cleaned)
        tic_match = _TIC_RE.match(cleaned)
        toi_match = _TOI_RE.match(cleaned)

        kic_id: int | None = int(kic_match.group(1)) if kic_match else None
        tic_id: int | None = int(tic_match.group(1)) if tic_match else None
        canonical_name = cleaned
        kepler_rows: list[dict[str, Any]] = []

        if kic_id is not None:
            kepler_rows = self.query_tap(
                f"select kepid,koi_name,kepler_name from keplernames where kepid={kic_id}"
            )
            canonical_name = f"KIC {kic_id}"
        elif koi_match is not None:
            koi_num = int(koi_match.group(1))
            koi_prefix = f"K{koi_num:05d}%"
            kepler_rows = self.query_tap(
                "select kepid,koi_name,kepler_name from keplernames "
                f"where koi_name like '{_escape_adql_literal(koi_prefix)}'"
            )
        elif tic_id is None and toi_match is None:
            esc = _escape_adql_literal(cleaned)
            kepler_rows = self.query_tap(
                "select kepid,koi_name,kepler_name from keplernames "
                f"where lower(kepler_name)=lower('{esc}') or lower(kepler_name) like lower('{esc} %')"
            )

        if kepler_rows:
            first_kepid = kepler_rows[0].get("kepid")
            if first_kepid is not None and str(first_kepid).isdigit():
                kic_id = int(first_kepid)
            kepler_name = str(kepler_rows[0].get("kepler_name") or "").strip()
            if kepler_name and not kic_match:
                canonical_name = kepler_name.rsplit(" ", 1)[0] if " " in kepler_name else kepler_name

        toi_rows: list[dict[str, Any]] = []
        if tic_id is not None or toi_match is not None:
            try:
                if tic_id is not None:
                    toi_rows = self.query_tap(
                        "select top 5 tid,toi,ra,dec,st_teff,st_rad,st_logg,st_dist "
                        f"from toi where tid={tic_id}"
                    )
                    if canonical_name == cleaned:
                        canonical_name = f"TIC {tic_id}"
                elif toi_match is not None:
                    toi_num = float(cleaned.upper().replace("TOI", "").replace("-", "").strip())
                    toi_rows = self.query_tap(
                        "select top 5 tid,toi,ra,dec,st_teff,st_rad,st_logg,st_dist "
                        f"from toi where floor(toi)={int(toi_num)} order by toi asc"
                    )
                    if toi_rows and toi_rows[0].get("tid"):
                        tic_id = int(toi_rows[0]["tid"])
                        canonical_name = f"TIC {tic_id}"
            except ArchiveNetworkError:
                toi_rows = []

        esc_host = _escape_adql_literal(canonical_name)
        esc_raw = _escape_adql_literal(cleaned)
        ps_rows = self.query_tap(
            "select pl_name,hostname,ra,dec,tic_id,pl_orbper,pl_rade,pl_bmasse,pl_eqt,"
            "st_teff,st_rad,st_mass,st_logg,sy_dist,disc_year,disc_facility "
            "from pscomppars "
            f"where lower(hostname)=lower('{esc_host}') "
            f"or lower(pl_name)=lower('{esc_raw}') "
            f"or lower(hostname)=lower('{esc_raw}')"
            + (f" or tic_id='TIC {tic_id}'" if tic_id is not None else "")
        )

        planets: list[PlanetSummary] = []
        ra_deg = None
        dec_deg = None
        st_teff = None
        st_rad = None
        st_mass = None
        st_logg = None
        sy_dist = None

        if toi_rows:
            ra_deg = _opt_float(toi_rows[0].get("ra"))
            dec_deg = _opt_float(toi_rows[0].get("dec"))
            st_teff = _opt_float(toi_rows[0].get("st_teff"))
            st_rad = _opt_float(toi_rows[0].get("st_rad"))
            st_logg = _opt_float(toi_rows[0].get("st_logg"))
            sy_dist = _opt_float(toi_rows[0].get("st_dist"))

        if ps_rows:
            canonical_name = str(ps_rows[0].get("hostname") or canonical_name)
            if tic_id is None and ps_rows[0].get("tic_id"):
                ps_tic = _TIC_RE.match(str(ps_rows[0].get("tic_id") or "").strip())
                if ps_tic:
                    tic_id = int(ps_tic.group(1))
            ra_deg = _opt_float(ps_rows[0].get("ra")) or ra_deg
            dec_deg = _opt_float(ps_rows[0].get("dec")) or dec_deg
            st_teff = _opt_float(ps_rows[0].get("st_teff")) or st_teff
            st_rad = _opt_float(ps_rows[0].get("st_rad")) or st_rad
            st_mass = _opt_float(ps_rows[0].get("st_mass"))
            st_logg = _opt_float(ps_rows[0].get("st_logg")) or st_logg
            sy_dist = _opt_float(ps_rows[0].get("sy_dist")) or sy_dist
            for row in ps_rows:
                planets.append(
                    PlanetSummary(
                        pl_name=str(row.get("pl_name") or ""),
                        hostname=str(row.get("hostname") or canonical_name),
                        pl_orbper_days=_opt_float(row.get("pl_orbper")),
                        pl_rade_earth=_opt_float(row.get("pl_rade")),
                        pl_bmasse_earth=_opt_float(row.get("pl_bmasse")),
                        pl_eqt_k=_opt_float(row.get("pl_eqt")),
                        disc_year=int(row["disc_year"]) if row.get("disc_year") else None,
                        disc_facility=str(row["disc_facility"])
                        if row.get("disc_facility")
                        else None,
                    )
                )

        return {
            "canonical_name": canonical_name,
            "kic_id": kic_id,
            "tic_id": tic_id,
            "ra_deg": ra_deg,
            "dec_deg": dec_deg,
            "stellar_teff_k": st_teff,
            "stellar_radius_solar": st_rad,
            "stellar_mass_solar": st_mass,
            "stellar_logg": st_logg,
            "distance_pc": sy_dist,
            "planets": planets,
        }


class NasaMastClient:
    """Client for NASA MAST API (Mast.Name.Lookup, Mast.Caom.Filtered, Mast.Caom.Products)."""

    def __init__(self, transport: HttpTransport) -> None:
        self.transport = transport

    def invoke(
        self,
        service: str,
        params: dict[str, Any],
        *,
        pagesize: int = 50,
        page: int = 1,
        timeout_override_sec: float | None = None,
        max_retries_override: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "service": service,
            "params": params,
            "format": "json",
            "pagesize": pagesize,
            "page": page,
        }
        encoded = urllib.parse.urlencode({"request": json.dumps(payload)}).encode("utf-8")
        raw = self.transport.request_bytes(
            MAST_INVOKE_URL,
            data=encoded,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout_override_sec=timeout_override_sec,
            max_retries_override=max_retries_override,
        )
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArchiveNetworkError(f"Invalid JSON from MAST service {service}: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ArchiveNetworkError(f"Unexpected MAST response format for {service}")
        if decoded.get("status") == "ERROR":
            raise ArchiveNetworkError(f"MAST returned error: {decoded.get('msg', 'unknown')}")
        return decoded

    def lookup_name(self, identifier: str) -> dict[str, Any] | None:
        res = self.invoke("Mast.Name.Lookup", {"input": identifier, "format": "json"})
        coords = res.get("resolvedCoordinate") or []
        if not coords:
            return None
        return coords[0]

    def search_observations(
        self,
        resolution: TargetResolution,
        *,
        mission: MissionType = MissionType.KEPLER,
        cadence: CadenceType = CadenceType.LONG,
    ) -> list[ObservationSummary]:
        """Retrieve available MAST light-curve observations for a resolved target."""
        filters: list[dict[str, Any]] = [
            {"paramName": "obs_collection", "values": [mission.value]},
            {"paramName": "dataproduct_type", "values": ["timeseries"]},
        ]

        if mission == MissionType.KEPLER and resolution.kic_id is not None:
            filters.append(
                {"paramName": "target_name", "values": [f"kplr{resolution.kic_id:09d}"]}
            )
        elif mission == MissionType.TESS and resolution.tic_id is not None:
            filters.append({"paramName": "target_name", "values": [str(resolution.tic_id)]})
        elif resolution.mast_target_name:
            filters.append({"paramName": "target_name", "values": [resolution.mast_target_name]})
        else:
            raise ObservationUnavailableError(
                f"Cannot query {mission.value} observations for {resolution.canonical_name}: "
                "missing KIC/TIC/MAST target identifier."
            )

        # Fail fast on Kepler CAOM queries (10s, no multi-attempt hang) so direct STScI archive fallback triggers quickly.
        caom_timeout = 10.0 if mission == MissionType.KEPLER and resolution.kic_id is not None else 18.0
        caom_retries = 1 if mission == MissionType.KEPLER and resolution.kic_id is not None else None
        res = self.invoke(
            "Mast.Caom.Filtered",
            {
                "columns": (
                    "obsid,obs_id,obs_collection,target_name,t_min,t_max,t_exptime,"
                    "dataproduct_type,dataURL,provenance_name,project,instrument_name"
                ),
                "filters": filters,
            },
            pagesize=100,
            timeout_override_sec=caom_timeout,
            max_retries_override=caom_retries,
        )

        rows = res.get("data") or []
        summaries: list[ObservationSummary] = []
        for row in rows:
            exptime = _opt_float(row.get("t_exptime"))
            row_cadence = _classify_cadence(exptime, str(row.get("obs_id") or ""))
            if cadence != CadenceType.ANY and row_cadence != cadence.value:
                continue
            obs_id_str = str(row.get("obs_id") or "")
            summaries.append(
                ObservationSummary(
                    obsid=int(row["obsid"]),
                    obs_id=obs_id_str,
                    mission=str(row.get("obs_collection") or mission.value),
                    target_name=str(row.get("target_name") or ""),
                    t_min_mjd=_opt_float(row.get("t_min")),
                    t_max_mjd=_opt_float(row.get("t_max")),
                    t_exptime_sec=exptime,
                    cadence_type=row_cadence,
                    dataproduct_type=str(row.get("dataproduct_type") or "timeseries"),
                    provenance_name=str(row.get("provenance_name") or mission.value),
                    project=str(row.get("project") or mission.value),
                    instrument_name=str(row.get("instrument_name") or mission.value),
                    data_url=str(row.get("dataURL")) if row.get("dataURL") else None,
                    quarter_or_sector=_parse_quarter_from_filename(obs_id_str),
                )
            )
        return summaries

    def list_lightcurve_products(
        self,
        observation: ObservationSummary,
        *,
        cadence: CadenceType = CadenceType.LONG,
        max_file_size_bytes: int = 15 * 1024 * 1024,
    ) -> list[ProductFile]:
        """List individual light curve FITS products, skipping large DVT/PDF/TPF/TAR files."""
        res = self.invoke(
            "Mast.Caom.Products",
            {"obsid": observation.obsid},
            pagesize=200,
            timeout_override_sec=12.0 if observation.mission == "Kepler" else 18.0,
            max_retries_override=1 if observation.mission == "Kepler" else None,
        )
        products = res.get("data") or []
        selected: list[ProductFile] = []

        for item in products:
            filename = str(item.get("productFilename") or "")
            data_uri = str(item.get("dataURI") or "")
            size_bytes = int(item.get("size") or 0)
            desc = str(item.get("description") or "")

            lower_name = filename.lower()
            if not lower_name.endswith(".fits"):
                continue
            if any(skip in lower_name for skip in ("_dvt.fits", "_tpf.fits", "_tp.fits", "_lpd-targ")):
                continue

            if observation.mission == "Kepler":
                if cadence == CadenceType.LONG and not lower_name.endswith("_llc.fits"):
                    continue
                if cadence == CadenceType.SHORT and not lower_name.endswith("_slc.fits"):
                    continue
                if cadence == CadenceType.ANY and not (
                    lower_name.endswith("_llc.fits") or lower_name.endswith("_slc.fits")
                ):
                    continue
            elif observation.mission == "TESS":
                if not (lower_name.endswith("_lc.fits") or lower_name.endswith("_llc.fits")):
                    continue
                if cadence == CadenceType.SHORT and observation.cadence_type != "short":
                    continue
                if cadence == CadenceType.LONG and observation.cadence_type != "long":
                    continue

            if size_bytes > max_file_size_bytes:
                continue

            download_url = f"{MAST_DOWNLOAD_URL}?{urllib.parse.urlencode({'uri': data_uri})}"
            selected.append(
                ProductFile(
                    obsid=observation.obsid,
                    obs_id=observation.obs_id,
                    mission=observation.mission,
                    filename=filename,
                    data_uri=data_uri,
                    download_url=download_url,
                    size_bytes=size_bytes,
                    description=desc,
                    cadence_type=observation.cadence_type,
                    quarter_or_sector=_parse_quarter_from_filename(filename)
                    or observation.quarter_or_sector,
                    t_min_mjd=observation.t_min_mjd,
                    t_max_mjd=observation.t_max_mjd,
                    t_exptime_sec=observation.t_exptime_sec,
                    provenance_name=observation.provenance_name,
                    project=observation.project,
                    instrument_name=observation.instrument_name,
                )
            )

        selected.sort(key=lambda p: p.filename)
        return selected

    def list_kepler_archive_products(
        self,
        resolution: TargetResolution,
        *,
        cadence: CadenceType = CadenceType.LONG,
        max_file_size_bytes: int = 15 * 1024 * 1024,
    ) -> tuple[list[ObservationSummary], list[ProductFile]]:
        """Direct fast listing from STScI Kepler lightcurves HTTP directory when MAST CAOM times out."""
        if resolution.kic_id is None:
            return [], []
        kic9 = f"{int(resolution.kic_id):09d}"
        prefix4 = kic9[:4]
        dir_url = f"https://archive.stsci.edu/pub/kepler/lightcurves/{prefix4}/{kic9}/"
        raw_html = self.transport.request_bytes(dir_url, timeout_override_sec=15.0)
        html = raw_html.decode("utf-8", errors="ignore")

        pattern = re.compile(
            rf'href=["\']?(kplr{kic9}-\d+_(llc|slc)\.fits)["\']?',
            re.IGNORECASE,
        )
        seen: set[str] = set()
        products: list[ProductFile] = []
        obsid_synthetic = int(resolution.kic_id)
        obs_id_str = f"kplr{kic9}_{cadence.value}_stsci"
        exptime = 58.85 if cadence == CadenceType.SHORT else 1765.5

        for match in pattern.finditer(html):
            filename = match.group(1)
            suffix_kind = match.group(2).lower()
            if filename in seen:
                continue
            seen.add(filename)
            if cadence == CadenceType.LONG and suffix_kind != "llc":
                continue
            if cadence == CadenceType.SHORT and suffix_kind != "slc":
                continue
            row_cadence = "short" if suffix_kind == "slc" else "long"
            download_url = f"{dir_url}{filename}"
            data_uri = f"mast:KEPLER/url/missions/kepler/lightcurves/{prefix4}/{kic9}/{filename}"
            products.append(
                ProductFile(
                    obsid=obsid_synthetic,
                    obs_id=obs_id_str,
                    mission="Kepler",
                    filename=filename,
                    data_uri=data_uri,
                    download_url=download_url,
                    size_bytes=min(max_file_size_bytes, 480_000 if row_cadence == "long" else 2_500_000),
                    description="STScI Kepler Archive Light Curve",
                    cadence_type=row_cadence,
                    quarter_or_sector=_parse_quarter_from_filename(filename),
                    t_min_mjd=None,
                    t_max_mjd=None,
                    t_exptime_sec=58.85 if row_cadence == "short" else 1765.5,
                    provenance_name="Kepler",
                    project="Kepler",
                    instrument_name="Kepler Photometer",
                )
            )

        products.sort(key=lambda p: p.filename)
        if not products:
            return [], []

        obs_summary = ObservationSummary(
            obsid=obsid_synthetic,
            obs_id=obs_id_str,
            mission="Kepler",
            target_name=f"kplr{kic9}",
            t_min_mjd=None,
            t_max_mjd=None,
            t_exptime_sec=exptime,
            cadence_type="short" if cadence == CadenceType.SHORT else "long",
            dataproduct_type="timeseries",
            provenance_name="Kepler",
            project="Kepler",
            instrument_name="Kepler Photometer",
            data_url=dir_url,
            quarter_or_sector=None,
        )
        return [obs_summary], products

    def download_product_bytes(self, product: ProductFile, max_file_size_bytes: int) -> bytes:
        return self.transport.request_bytes(product.download_url, max_bytes=max_file_size_bytes)


def search_with_lightkurve_if_requested(
    identifier: str,
    *,
    mission: MissionType,
    cadence: CadenceType,
    download_dir: Path,
    max_files: int,
) -> list[Path] | None:
    """Optional Lightkurve native search/download helper when lightkurve is installed."""
    if not _is_lightkurve_available():
        return None
    import lightkurve as lk

    cadence_arg = None if cadence == CadenceType.ANY else cadence.value
    search_result = lk.search_lightcurve(
        identifier,
        mission=mission.value,
        cadence=cadence_arg,
    )
    if len(search_result) == 0:
        raise ObservationUnavailableError(
            f"Lightkurve found no {mission.value} observations for {identifier}"
        )
    subset = search_result[:max_files]
    paths: list[Path] = []
    for row in subset:
        lc = row.download(download_dir=str(download_dir))
        if hasattr(lc, "filename") and lc.filename:
            paths.append(Path(lc.filename))
    return paths


def resolve_target_combined(
    identifier: str,
    tap_client: NasaExoplanetArchiveClient,
    mast_client: NasaMastClient,
) -> TargetResolution:
    """Resolve target via NASA Exoplanet Archive TAP + MAST Name Lookup."""
    cleaned = validate_identifier(identifier)
    tap_info = tap_client.resolve_kepler_identifiers(cleaned)
    mast_coord = None

    try:
        mast_coord = mast_client.lookup_name(tap_info["canonical_name"])
    except ArchiveNetworkError:
        mast_coord = None

    kic_id = tap_info["kic_id"]
    tic_id = tap_info["tic_id"]
    ra_deg = tap_info["ra_deg"]
    dec_deg = tap_info["dec_deg"]

    if mast_coord:
        if ra_deg is None:
            ra_deg = _opt_float(mast_coord.get("ra"))
        if dec_deg is None:
            dec_deg = _opt_float(mast_coord.get("decl"))

    if kic_id is None and tic_id is None and mast_coord is None and not tap_info["planets"]:
        raise TargetNotFoundError(
            f"Target {cleaned!r} could not be resolved in NASA Exoplanet Archive or MAST."
        )

    mast_target_name = f"kplr{kic_id:09d}" if kic_id is not None else (
        str(tic_id) if tic_id is not None else tap_info["canonical_name"]
    )

    return TargetResolution(
        query_identifier=cleaned,
        canonical_name=tap_info["canonical_name"],
        kic_id=kic_id,
        tic_id=tic_id,
        mast_target_name=mast_target_name,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        stellar_teff_k=tap_info["stellar_teff_k"],
        stellar_radius_solar=tap_info["stellar_radius_solar"],
        stellar_mass_solar=tap_info["stellar_mass_solar"],
        stellar_logg=tap_info.get("stellar_logg"),
        distance_pc=tap_info["distance_pc"],
        resolver_source="NASA Exoplanet Archive TAP + MAST Name Lookup",
        planets=tap_info["planets"],
    )


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _classify_cadence(exptime_sec: float | None, obs_id: str) -> str:
    lower = obs_id.lower()
    if "_slc" in lower or "-a_fast" in lower:
        return "short"
    if "_llc" in lower:
        return "long"
    if exptime_sec is not None:
        return "short" if exptime_sec < 300.0 else "long"
    if "_lc" in lower:
        return "long"
    return "long"
