"""Service layer for searching astronomical targets, resolving dossiers, and listing KOI candidates."""

from __future__ import annotations

import re
from typing import Any

from app.acquisition.exceptions import ArchiveNetworkError, ObservationUnavailableError
from app.acquisition.nasa_clients import (
    HttpTransport,
    NasaExoplanetArchiveClient,
    validate_identifier,
)
from app.acquisition.service import NasaDataAcquisitionService
from app.core.cache import get_api_cache
from app.core.errors import ApiDomainError
from app.core.logging import get_logger

logger = get_logger("services.targets")

_KIC_NUM_RE = re.compile(r"^(?:KIC|KPLR)\s*0*(\d{1,9})$", re.IGNORECASE)
_KOI_PREFIX_RE = re.compile(r"^(?:KOI|K)\s*[- ]?0*(\d{1,5})(?:\.(\d{1,2}))?$", re.IGNORECASE)
_ALLOWED_DISPOSITIONS = {"ALL", "CANDIDATE", "CONFIRMED", "FALSE POSITIVE"}

KOI_PUBLIC_COLUMNS = (
    "kepoi_name,kepid,koi_disposition,koi_period,koi_time0bk,koi_duration,"
    "koi_depth,koi_model_snr,koi_impact,koi_ror,koi_dor,koi_steff,"
    "koi_slogg,koi_srad,koi_kepmag"
)


def _escape_adql(value: str) -> str:
    return value.replace("'", "''")


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _normalize_koi_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "kepoi_name": str(row.get("kepoi_name") or "").strip(),
        "kepid": int(row["kepid"]),
        "koi_disposition": str(row.get("koi_disposition") or "").strip(),
        "koi_period": _opt_float(row.get("koi_period")),
        "koi_time0bk": _opt_float(row.get("koi_time0bk")),
        "koi_duration": _opt_float(row.get("koi_duration")),
        "koi_depth": _opt_float(row.get("koi_depth")),
        "koi_model_snr": _opt_float(row.get("koi_model_snr")),
        "koi_impact": _opt_float(row.get("koi_impact")),
        "koi_ror": _opt_float(row.get("koi_ror")),
        "koi_dor": _opt_float(row.get("koi_dor")),
        "koi_steff": _opt_float(row.get("koi_steff")),
        "koi_slogg": _opt_float(row.get("koi_slogg")),
        "koi_srad": _opt_float(row.get("koi_srad")),
        "koi_kepmag": _opt_float(row.get("koi_kepmag")),
    }


def fetch_kois_for_target(
    *,
    kic_id: int | None = None,
    kepoi_name: str | None = None,
) -> list[dict[str, Any]]:
    """Query NASA Exoplanet Archive TAP cumulative KOI table without exposing vetting flags."""
    if kic_id is None and not kepoi_name:
        return []

    cache = get_api_cache()
    cache_key = f"koi_lookup:{kic_id}:{kepoi_name}"
    cached = cache.get(cache_key)
    if cached is not None:
        return list(cached)

    tap = NasaExoplanetArchiveClient(HttpTransport(timeout_sec=25.0))
    if kepoi_name:
        esc = _escape_adql(kepoi_name.strip().upper())
        adql = f"select {KOI_PUBLIC_COLUMNS} from cumulative where kepoi_name='{esc}'"
    else:
        adql = f"select {KOI_PUBLIC_COLUMNS} from cumulative where kepid={int(kic_id)}"

    rows = tap.query_tap(adql)
    normalized = [_normalize_koi_row(r) for r in rows if r.get("kepoi_name") and r.get("kepid")]
    normalized.sort(key=lambda r: r["kepoi_name"])
    cache.set(cache_key, normalized, ttl_sec=900.0)
    return normalized


def search_targets(query: str, *, limit: int = 20) -> dict[str, Any]:
    """Search targets across NASA Exoplanet Archive TAP and local seed catalog."""
    cleaned = validate_identifier(query)
    limit = max(1, min(50, int(limit)))

    cache = get_api_cache()
    cache_key = f"target_search:{cleaned.lower()}:{limit}"
    cached = cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    acq = NasaDataAcquisitionService()
    results_by_key: dict[str, dict[str, Any]] = {}

    try:
        resolved = acq.search_target(cleaned)
        res_dict = resolved.to_dict()
        kois = (
            fetch_kois_for_target(kic_id=resolved.kic_id)
            if resolved.kic_id is not None
            else []
        )
        key = str(resolved.kic_id or resolved.canonical_name.lower())
        results_by_key[key] = {
            "canonical_name": resolved.canonical_name,
            "kic_id": resolved.kic_id,
            "kepoi_names": [k["kepoi_name"] for k in kois],
            "koi_dispositions": sorted({k["koi_disposition"] for k in kois if k["koi_disposition"]}),
            "planet_count": len(res_dict.get("planets", [])),
            "stellar_teff_k": resolved.stellar_teff_k,
            "stellar_radius_solar": resolved.stellar_radius_solar,
            "source": resolved.resolver_source,
        }
    except Exception as exc:
        logger.info("Direct target resolution did not match, falling back to prefix search", extra={"structured": {"query": cleaned, "detail": str(exc)}})

    tap = NasaExoplanetArchiveClient(HttpTransport(timeout_sec=20.0))
    kic_match = _KIC_NUM_RE.match(cleaned)
    koi_match = _KOI_PREFIX_RE.match(cleaned)

    if koi_match:
        koi_num = int(koi_match.group(1))
        prefix = f"K{koi_num:05d}%"
        tap_rows = tap.query_tap(
            f"select top {limit} {KOI_PUBLIC_COLUMNS} from cumulative where kepoi_name like '{_escape_adql(prefix)}'"
        )
        for row in tap_rows:
            norm = _normalize_koi_row(row)
            key = str(norm["kepid"])
            entry = results_by_key.setdefault(
                key,
                {
                    "canonical_name": f"KIC {norm['kepid']}",
                    "kic_id": norm["kepid"],
                    "kepoi_names": [],
                    "koi_dispositions": [],
                    "planet_count": 0,
                    "stellar_teff_k": norm["koi_steff"],
                    "stellar_radius_solar": norm["koi_srad"],
                    "source": "nasa_exoplanet_archive_koi_cumulative",
                },
            )
            if norm["kepoi_name"] not in entry["kepoi_names"]:
                entry["kepoi_names"].append(norm["kepoi_name"])
            if norm["koi_disposition"] and norm["koi_disposition"] not in entry["koi_dispositions"]:
                entry["koi_dispositions"].append(norm["koi_disposition"])
    elif not kic_match:
        esc = _escape_adql(cleaned)
        name_rows = tap.query_tap(
            f"select top {limit} kepid,koi_name,kepler_name from keplernames "
            f"where lower(kepler_name) like lower('%{esc}%') or lower(koi_name) like lower('{esc}%')"
        )
        for row in name_rows:
            raw_kepid = row.get("kepid")
            kepid = int(raw_kepid) if raw_kepid is not None and str(raw_kepid).isdigit() else None
            kepler_name = str(row.get("kepler_name") or "").strip()
            host = kepler_name.rsplit(" ", 1)[0] if " " in kepler_name else (kepler_name or f"KIC {kepid}")
            key = str(kepid or host.lower())
            entry = results_by_key.setdefault(
                key,
                {
                    "canonical_name": host,
                    "kic_id": kepid,
                    "kepoi_names": [],
                    "koi_dispositions": [],
                    "planet_count": 0,
                    "stellar_teff_k": None,
                    "stellar_radius_solar": None,
                    "source": "nasa_exoplanet_archive_keplernames",
                },
            )
            koi_name = str(row.get("koi_name") or "").strip()
            if koi_name and koi_name not in entry["kepoi_names"]:
                entry["kepoi_names"].append(koi_name)
            if kepler_name:
                entry["planet_count"] += 1

    for seed in acq.load_seed_targets():
        haystack = f"{seed.get('identifier', '')} {seed.get('kic_id', '')} {seed.get('koi', '')}".lower()
        if cleaned.lower() in haystack:
            key = str(seed["kic_id"])
            results_by_key.setdefault(
                key,
                {
                    "canonical_name": str(seed["identifier"]),
                    "kic_id": int(seed["kic_id"]),
                    "kepoi_names": [str(seed["koi"])] if seed.get("koi") else [],
                    "koi_dispositions": ["CONFIRMED"],
                    "planet_count": 1,
                    "stellar_teff_k": None,
                    "stellar_radius_solar": None,
                    "source": "exo_scan_seed_catalog",
                },
            )

    hits = list(results_by_key.values())[:limit]
    if not hits:
        raise ApiDomainError(
            status_code=404,
            code="TARGET_NOT_FOUND",
            message=f"No astronomical targets matched query {cleaned!r}.",
        )

    payload = {
        "query": cleaned,
        "count": len(hits),
        "cached": False,
        "results": hits,
    }
    cache.set(cache_key, payload, ttl_sec=600.0)
    return payload


def get_target_profile(target_id: str, *, include_products: bool = True) -> dict[str, Any]:
    """Retrieve complete stellar, planet, KOI, and MAST product profile for a target."""
    cleaned = validate_identifier(target_id)
    cache = get_api_cache()
    cache_key = f"target_profile:{cleaned.lower()}:{include_products}"
    cached = cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    acq = NasaDataAcquisitionService()
    observations_payload: list[dict[str, Any]] = []
    products_payload: list[dict[str, Any]] = []
    observations_error: str | None = None

    if include_products:
        try:
            target_res, obs, prods = acq.list_products(cleaned)
            observations_payload = [o.to_dict() for o in obs]
            products_payload = [p.to_dict() for p in prods]
        except (ObservationUnavailableError, ArchiveNetworkError) as exc:
            observations_error = str(exc)
            logger.warning(
                "MAST observation listing degraded for target profile",
                extra={"structured": {"target": cleaned, "error": observations_error}},
            )
            target_res = acq.search_target(cleaned)
    else:
        target_res = acq.search_target(cleaned)

    kois = fetch_kois_for_target(kic_id=target_res.kic_id) if target_res.kic_id else []
    payload = {
        "target": target_res.to_dict(),
        "koi_entries": kois,
        "observations": observations_payload,
        "products": products_payload,
        "observations_error": observations_error,
        "cached": False,
    }
    cache.set(cache_key, payload, ttl_sec=900.0)
    return payload


def list_candidates(
    *,
    disposition: str = "ALL",
    min_snr: float | None = None,
    max_period: float | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Query Kepler Objects of Interest (CANDIDATE / CONFIRMED / FALSE POSITIVE) via NASA TAP."""
    disp_norm = disposition.strip().upper()
    if disp_norm not in _ALLOWED_DISPOSITIONS:
        raise ApiDomainError(
            status_code=400,
            code="INVALID_DISPOSITION_FILTER",
            message=f"disposition must be one of {sorted(_ALLOWED_DISPOSITIONS)}",
        )
    limit = max(1, min(200, int(limit)))
    offset = max(0, int(offset))

    cache = get_api_cache()
    cache_key = f"candidates:{disp_norm}:{min_snr}:{max_period}:{limit}:{offset}"
    cached = cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    where_clause = (
        f"where koi_disposition='{_escape_adql(disp_norm)}'"
        if disp_norm != "ALL"
        else "where koi_disposition in ('CANDIDATE','CONFIRMED','FALSE POSITIVE')"
    )
    fetch_cap = min(2000, max(300, (offset + limit) * 3))
    adql = f"select top {fetch_cap} {KOI_PUBLIC_COLUMNS} from cumulative {where_clause}"

    tap = NasaExoplanetArchiveClient(HttpTransport(timeout_sec=25.0))
    raw_rows = tap.query_tap(adql)

    filtered: list[dict[str, Any]] = []
    for row in raw_rows:
        if not row.get("kepoi_name") or not row.get("kepid"):
            continue
        item = _normalize_koi_row(row)
        if min_snr is not None and (item["koi_model_snr"] is None or item["koi_model_snr"] < min_snr):
            continue
        if max_period is not None and (item["koi_period"] is None or item["koi_period"] > max_period):
            continue
        filtered.append(item)

    filtered.sort(key=lambda r: r["kepoi_name"])
    page = filtered[offset : offset + limit]

    payload = {
        "disposition_filter": disp_norm,
        "total_returned": len(page),
        "limit": limit,
        "offset": offset,
        "cached": False,
        "candidates": page,
    }
    cache.set(cache_key, payload, ttl_sec=900.0)
    return payload
