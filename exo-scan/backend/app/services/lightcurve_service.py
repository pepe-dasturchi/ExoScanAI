"""Service layer for selective Kepler/MAST light curve acquisition and series retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.acquisition import CadenceType, MissionType, NasaDataAcquisitionService
from app.acquisition.exceptions import ObservationUnavailableError
from app.acquisition.nasa_clients import validate_identifier
from app.core.logging import get_logger

logger = get_logger("services.lightcurves")


def get_target_lightcurve(
    target_id: str,
    *,
    mission: MissionType = MissionType.KEPLER,
    cadence: CadenceType = CadenceType.LONG,
    product_filename: str | None = None,
    max_points: int = 2500,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Acquire or load cached Kepler light-curve time series and provenance metadata."""
    cleaned = validate_identifier(target_id)
    max_points = max(50, min(10000, int(max_points)))

    acq = NasaDataAcquisitionService()
    target_res, _observations, products = acq.list_products(
        cleaned, mission=mission, cadence=cadence
    )
    if not products:
        raise ObservationUnavailableError(
            f"No light-curve products found for {target_res.canonical_name} on {mission.value}"
        )

    _, downloads = acq.download_observations(
        cleaned,
        mission=mission,
        cadence=cadence,
        max_files=1,
        force_refresh=force_refresh,
        product_filename=product_filename,
    )
    if not downloads:
        raise ObservationUnavailableError(
            f"Unable to acquire light-curve FITS for {target_res.canonical_name}"
        )

    first = downloads[0]
    lc = acq.load_lightcurve(Path(first.local_fits_path))
    lc_dict = lc.to_dict()
    n = len(lc_dict["time"])
    if n > max_points:
        step = max(1, n // max_points)
        lc_dict["time"] = lc_dict["time"][::step]
        lc_dict["pdcsap_flux"] = lc_dict["pdcsap_flux"][::step]
        lc_dict["pdcsap_flux_err"] = lc_dict["pdcsap_flux_err"][::step]
        lc_dict["sap_flux"] = lc_dict["sap_flux"][::step]
        lc_dict["quality"] = lc_dict["quality"][::step]
        lc_dict["downsampled_step"] = step

    logger.info(
        "Served target lightcurve",
        extra={
            "structured": {
                "target": target_res.canonical_name,
                "filename": first.filename,
                "cache_hit": first.cache_hit,
                "points_returned": len(lc_dict["time"]),
            }
        },
    )

    return {
        "target": target_res.to_dict(),
        "cache_hit": first.cache_hit,
        "provenance": first.provenance.to_dict(),
        "lightcurve": lc_dict,
        "available_products": [p.to_dict() for p in products],
    }
