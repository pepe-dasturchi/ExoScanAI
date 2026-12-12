"""CLI for searching, listing, downloading, and inspecting NASA Kepler/TESS observations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from app.acquisition import (
    CadenceType,
    ExoScanAcquisitionError,
    MissionType,
    NasaDataAcquisitionService,
)
from app.preprocessing import PhotometricPreprocessor, PreprocessingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exoscan-acquire",
        description="Search, download, and preprocess official NASA MAST / Kepler light curves.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("seeds", help="List the curated starter catalog of known Kepler targets.")

    p_search = sub.add_parser("search", help="Resolve an astronomical target identifier.")
    p_search.add_argument("target", help="Target name or ID (e.g., 'Kepler-10', 'KIC 11904151').")

    p_list = sub.add_parser("list", help="List available NASA MAST observations and products.")
    p_list.add_argument("target", help="Target name or ID.")
    p_list.add_argument(
        "--mission",
        choices=[m.value for m in MissionType],
        default=MissionType.KEPLER.value,
    )
    p_list.add_argument(
        "--cadence",
        choices=[c.value for c in CadenceType],
        default=CadenceType.LONG.value,
    )

    p_dl = sub.add_parser("download", help="Download selected FITS light curves with provenance.")
    p_dl.add_argument("target", help="Target name or ID.")
    p_dl.add_argument(
        "--mission",
        choices=[m.value for m in MissionType],
        default=MissionType.KEPLER.value,
    )
    p_dl.add_argument(
        "--cadence",
        choices=[c.value for c in CadenceType],
        default=CadenceType.LONG.value,
    )
    p_dl.add_argument(
        "--max-files",
        type=int,
        default=1,
        help="Maximum light curve FITS files to download (default: 1, max: 20).",
    )
    p_dl.add_argument(
        "--product",
        default=None,
        help="Optional exact FITS product filename to download.",
    )
    p_dl.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass local cache and re-download from NASA MAST.",
    )
    p_dl.add_argument(
        "--include-series",
        action="store_true",
        help="In JSON mode, include parsed TIME/PDCSAP_FLUX arrays for plotting.",
    )
    p_dl.add_argument(
        "--max-points",
        type=int,
        default=2500,
        help="Max light curve samples returned when --include-series is set.",
    )

    p_inspect = sub.add_parser("inspect", help="Parse and summarize a cached local FITS file.")
    p_inspect.add_argument("fits_path", help="Path to a cached FITS file inside data/raw.")
    p_inspect.add_argument("--include-series", action="store_true")
    p_inspect.add_argument("--max-points", type=int, default=2500)

    p_prep = sub.add_parser(
        "preprocess",
        help="Run the 9-stage photometric preprocessing pipeline on a cached FITS file.",
    )
    p_prep.add_argument("fits_path", help="Path to a cached FITS file inside data/raw.")
    p_prep.add_argument("--channel", choices=["pdcsap", "sap"], default="pdcsap")
    p_prep.add_argument(
        "--quality-mask",
        choices=["default", "hard", "hardest", "none"],
        default="default",
    )
    p_prep.add_argument("--norm", choices=["median", "mean", "ppm"], default="median")
    p_prep.add_argument("--sigma-upper", type=float, default=4.5)
    p_prep.add_argument("--sigma-lower", type=float, default=8.0)
    p_prep.add_argument("--no-dip-protect", action="store_true")
    p_prep.add_argument(
        "--detrend",
        choices=["savgol", "running_median", "none"],
        default="savgol",
    )
    p_prep.add_argument("--window", type=int, default=101)
    p_prep.add_argument("--polyorder", type=int, default=2)
    p_prep.add_argument("--iterations", type=int, default=3)
    p_prep.add_argument("--period", type=float, default=None)
    p_prep.add_argument("--epoch", type=float, default=None)
    p_prep.add_argument("--duration", type=float, default=None)
    p_prep.add_argument("--no-bls", action="store_true")
    p_prep.add_argument("--no-save", action="store_true")
    p_prep.add_argument("--max-points", type=int, default=3000)

    return parser


def _downsample_series(lc_dict: dict[str, Any], max_points: int) -> dict[str, Any]:
    times = lc_dict["time"]
    n = len(times)
    if n <= max_points or max_points <= 0:
        return lc_dict
    step = max(1, n // max_points)
    lc_dict["time"] = times[::step]
    lc_dict["pdcsap_flux"] = lc_dict["pdcsap_flux"][::step]
    lc_dict["pdcsap_flux_err"] = lc_dict["pdcsap_flux_err"][::step]
    lc_dict["sap_flux"] = lc_dict["sap_flux"][::step]
    lc_dict["quality"] = lc_dict["quality"][::step]
    lc_dict["downsampled_step"] = step
    return lc_dict


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    service = NasaDataAcquisitionService()

    try:
        if args.command == "seeds":
            seeds = service.load_seed_targets()
            if args.as_json:
                print(json.dumps({"seed_targets": seeds}, indent=2))
            else:
                for item in seeds:
                    print(f"{item['identifier']:16} | KIC {item['kic_id']} | {item['notes']}")
            return 0

        if args.command == "search":
            res = service.search_target(args.target)
            if args.as_json:
                print(json.dumps({"target": res.to_dict()}, indent=2))
            else:
                print(f"Target: {res.canonical_name} (KIC: {res.kic_id}, RA={res.ra_deg}, Dec={res.dec_deg})")
                for p in res.planets:
                    print(f"  - {p.pl_name}: period={p.pl_orbper_days} d, radius={p.pl_rade_earth} R_earth")
            return 0

        if args.command == "list":
            res, observations, products = service.list_products(
                args.target,
                mission=MissionType(args.mission),
                cadence=CadenceType(args.cadence),
            )
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "target": res.to_dict(),
                            "observations": [o.to_dict() for o in observations],
                            "products": [p.to_dict() for p in products],
                        },
                        indent=2,
                    )
                )
            else:
                print(
                    f"Target: {res.canonical_name} (KIC {res.kic_id}) | "
                    f"{len(observations)} observation(s), {len(products)} FITS file(s)"
                )
                for p in products:
                    kb = p.size_bytes / 1024.0
                    print(f"  - {p.filename} ({kb:.1f} KB, {p.cadence_type}, obsid={p.obsid})")
            return 0

        if args.command == "download":
            res, downloads = service.download_observations(
                args.target,
                mission=MissionType(args.mission),
                cadence=CadenceType(args.cadence),
                max_files=args.max_files,
                force_refresh=args.refresh,
                product_filename=args.product,
            )
            payload: dict[str, Any] = {
                "target": res.to_dict(),
                "downloads": [d.to_dict() for d in downloads],
            }
            if args.include_series and downloads:
                lc = service.load_lightcurve(Path(downloads[0].local_fits_path))
                payload["lightcurve"] = _downsample_series(lc.to_dict(), args.max_points)

            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Acquired {len(downloads)} file(s) for {res.canonical_name}:")
                for d in downloads:
                    status = "CACHE HIT" if d.cache_hit else "DOWNLOADED"
                    print(
                        f"  [{status}] {d.filename} -> {d.local_fits_path}\n"
                        f"             Provenance: {d.provenance_path}\n"
                        f"             Cadences: {d.provenance.valid_cadences}/{d.provenance.total_cadences} valid"
                    )
            return 0

        if args.command == "inspect":
            lc = service.load_lightcurve(Path(args.fits_path))
            lc_dict = lc.to_dict()
            if not args.include_series:
                for key in ("time", "pdcsap_flux", "pdcsap_flux_err", "sap_flux", "quality"):
                    lc_dict[key] = f"<{len(lc_dict[key])} samples>"
            else:
                lc_dict = _downsample_series(lc_dict, args.max_points)
            if args.as_json:
                print(json.dumps({"lightcurve": lc_dict}, indent=2))
            else:
                print(
                    f"{lc.filename} | {lc.mission} | {lc.target_name} | "
                    f"Q/S={lc.quarter_or_sector} | {lc.valid_cadences}/{lc.total_cadences} valid"
                )
            return 0

        if args.command == "preprocess":
            cfg = PreprocessingConfig(
                flux_channel=args.channel,
                quality_mask_mode=args.quality_mask,
                normalization_mode=args.norm,
                sigma_upper=args.sigma_upper,
                sigma_lower=args.sigma_lower,
                protect_coherent_dips=not args.no_dip_protect,
                detrend_method=args.detrend,
                detrend_window_cadences=args.window,
                detrend_polyorder=args.polyorder,
                detrend_iterations=args.iterations,
                period_days=args.period,
                epoch_bjd=args.epoch,
                transit_duration_hours=args.duration,
                run_bls_search=not args.no_bls,
            )
            preprocessor = PhotometricPreprocessor()
            result = preprocessor.run_on_fits(
                Path(args.fits_path),
                config=cfg,
                save_outputs=not args.no_save,
            )
            if args.as_json:
                print(json.dumps({"preprocessing": result.to_dict(max_points=args.max_points)}, indent=2))
            else:
                nm = result.noise_metrics
                print(
                    f"Preprocessed {result.source_filename} ({result.target_name})\n"
                    f"  Retained: {len(result.processed_time)}/{result.quality_report.total_raw_cadences} "
                    f"({nm.retention_percent}%)\n"
                    f"  CDPP 6.5hr: {nm.raw_cdpp_6_5hr_ppm} ppm -> {nm.processed_cdpp_6_5hr_ppm} ppm "
                    f"({nm.noise_improvement_factor}x)\n"
                    f"  Manifest: {result.manifest_path or 'not saved (--no-save)'}"
                )
            return 0

    except ExoScanAcquisitionError as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc), "error_type": type(exc).__name__}))
        else:
            print(f"Error [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
