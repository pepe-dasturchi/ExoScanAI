"""Reproducible Photometric Preprocessing Pipeline orchestrator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.acquisition.cache import compute_sha256, safe_resolve_within
from app.acquisition.exceptions import DataValidationError
from app.acquisition.fits_parser import parse_lightcurve_fits
from app.acquisition.models import LightCurveData
from app.config import Settings, get_settings
from app.preprocessing.models import (
    PreprocessingConfig,
    PreprocessingResult,
    PreprocessingStepLog,
)
from app.preprocessing.operations import (
    _median_dt_days,
    compute_effective_window_cadences,
    detect_scientific_engine,
    step_detrend_lightcurve,
    step_missing_and_quality_filter,
    step_noise_and_quality_analysis,
    step_normalize_flux,
    step_phase_fold_and_inspect,
    step_detect_outliers,
)


def stitch_lightcurves(lightcurves: list[LightCurveData]) -> LightCurveData:
    """Concatenate and time-sort multiple quarters/sectors after median normalization per segment."""
    if not lightcurves:
        raise DataValidationError("Cannot stitch empty lightcurves list")
    if len(lightcurves) == 1:
        return lightcurves[0]

    ordered = sorted(
        lightcurves,
        key=lambda item: min((t for t in item.time if t == t), default=0.0),
    )
    first = ordered[0]
    all_time: list[float] = []
    all_pdcsap: list[float | None] = []
    all_pdcsap_err: list[float | None] = []
    all_sap: list[float | None] = []
    all_quality: list[int] = []

    from statistics import median

    for lc in ordered:
        valid_pdc = [v for v in lc.pdcsap_flux if v is not None and v == v and v > 0]
        pdc_med = float(median(valid_pdc)) if valid_pdc else 1.0
        if pdc_med == 0.0:
            pdc_med = 1.0

        valid_sap = [v for v in lc.sap_flux if v is not None and v == v and v > 0]
        sap_med = float(median(valid_sap)) if valid_sap else 1.0
        if sap_med == 0.0:
            sap_med = 1.0

        for i, t in enumerate(lc.time):
            all_time.append(t)
            p_val = lc.pdcsap_flux[i] if i < len(lc.pdcsap_flux) else None
            e_val = lc.pdcsap_flux_err[i] if i < len(lc.pdcsap_flux_err) else None
            s_val = lc.sap_flux[i] if i < len(lc.sap_flux) else None
            q_val = lc.quality[i] if i < len(lc.quality) else 0
            all_pdcsap.append((p_val / pdc_med) if (p_val is not None and p_val == p_val) else None)
            all_pdcsap_err.append((e_val / pdc_med) if (e_val is not None and e_val == e_val) else None)
            all_sap.append((s_val / sap_med) if (s_val is not None and s_val == s_val) else None)
            all_quality.append(int(q_val))

    valid_cadences = sum(1 for v in all_pdcsap if v is not None)
    return LightCurveData(
        filename=f"{first.filename}+stitched({len(ordered)})",
        mission=first.mission,
        target_name=first.target_name,
        kic_id=first.kic_id,
        quarter_or_sector=first.quarter_or_sector,
        bjd_ref=first.bjd_ref,
        date_obs_utc=first.date_obs_utc,
        date_end_utc=ordered[-1].date_end_utc,
        flux_unit="normalized",
        time_unit=first.time_unit,
        parser_engine=first.parser_engine,
        total_cadences=len(all_time),
        valid_cadences=valid_cadences,
        missing_cadences=len(all_time) - valid_cadences,
        time=all_time,
        pdcsap_flux=all_pdcsap,
        pdcsap_flux_err=all_pdcsap_err,
        sap_flux=all_sap,
        quality=all_quality,
        primary_headers=first.primary_headers,
        lightcurve_headers=first.lightcurve_headers,
    )


class PhotometricPreprocessor:
    """Deterministic pipeline converting raw NASA FITS light curves into processed time series."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def run_on_lightcurve(
        self,
        lc: LightCurveData,
        *,
        source_fits_path: Path,
        config: PreprocessingConfig | None = None,
        save_outputs: bool = True,
    ) -> PreprocessingResult:
        cfg = config or PreprocessingConfig()
        engine = detect_scientific_engine()
        step_logs: list[PreprocessingStepLog] = []

        raw_flux_channel = (
            lc.pdcsap_flux if cfg.flux_channel == "pdcsap" else lc.sap_flux
        )
        raw_err_channel = (
            lc.pdcsap_flux_err if cfg.flux_channel == "pdcsap" else [None] * len(lc.time)
        )

        (
            valid_t,
            valid_f,
            valid_e,
            orig_idx,
            raw_status,
            quality_report,
        ) = step_missing_and_quality_filter(
            time=lc.time,
            flux_raw=raw_flux_channel,
            flux_err_raw=raw_err_channel,
            quality=lc.quality,
            quality_mask_mode=cfg.quality_mask_mode,
        )

        step_logs.append(
            PreprocessingStepLog(
                step_index=1,
                operation="missing_value_and_quality_filter",
                engine=engine,
                parameters={
                    "flux_channel": cfg.flux_channel,
                    "quality_mask_mode": cfg.quality_mask_mode,
                },
                input_count=len(lc.time),
                output_count=len(valid_t),
                flagged_or_excluded=len(lc.time) - len(valid_t),
                notes=(
                    f"Missing time={quality_report.missing_time_count}, "
                    f"missing flux={quality_report.missing_flux_count}, "
                    f"nonpositive={quality_report.nonpositive_flux_count}, "
                    f"quality flagged={quality_report.quality_flagged_count}."
                ),
            )
        )

        if len(valid_t) < 5:
            raise DataValidationError(
                f"Insufficient valid cadences ({len(valid_t)}) remaining in {lc.filename} after filtering."
            )

        norm_f, norm_e, baseline_flux = step_normalize_flux(
            valid_f, valid_e, cfg.normalization_mode
        )
        if cfg.normalization_mode == "ppm":
            raw_norm_overlay = [
                (((v / baseline_flux) - 1.0) * 1e6)
                if (v is not None and baseline_flux != 0.0 and v > 0.0)
                else None
                for v in raw_flux_channel
            ]
        else:
            raw_norm_overlay = [
                (v / baseline_flux)
                if (v is not None and baseline_flux != 0.0 and v > 0.0)
                else None
                for v in raw_flux_channel
            ]

        step_logs.append(
            PreprocessingStepLog(
                step_index=2,
                operation="flux_normalization",
                engine=engine,
                parameters={"mode": cfg.normalization_mode},
                input_count=len(valid_f),
                output_count=len(norm_f),
                flagged_or_excluded=0,
                notes=f"Normalized {cfg.flux_channel.upper()} by baseline={baseline_flux:.4f} e-/s.",
            )
        )

        clean_t, clean_f, clean_e, outlier_report = step_detect_outliers(
            time=valid_t,
            norm_flux=norm_f,
            norm_err=norm_e,
            orig_indices=orig_idx,
            raw_status=raw_status,
            sigma_upper=cfg.sigma_upper,
            sigma_lower=cfg.sigma_lower,
            protect_coherent_dips=cfg.protect_coherent_dips,
            normalization_mode=cfg.normalization_mode,
        )

        step_logs.append(
            PreprocessingStepLog(
                step_index=3,
                operation="asymmetric_outlier_detection",
                engine=engine,
                parameters={
                    "sigma_upper": cfg.sigma_upper,
                    "sigma_lower": cfg.sigma_lower,
                    "protect_coherent_dips": cfg.protect_coherent_dips,
                },
                input_count=len(valid_t),
                output_count=len(clean_t),
                flagged_or_excluded=outlier_report.upper_outliers_flagged
                + outlier_report.lower_outliers_flagged,
                notes=(
                    f"Flagged {outlier_report.upper_outliers_flagged} upper flares/cosmic rays, "
                    f"{outlier_report.lower_outliers_flagged} isolated downward spikes; "
                    f"protected {outlier_report.coherent_dips_protected} coherent dip cadences."
                ),
            )
        )

        eff_cadences, eff_dt_days, _ = compute_effective_window_cadences(clean_t, cfg)
        detrended_f, detrended_e, trend_model, detrend_warnings = step_detrend_lightcurve(
            time=clean_t,
            norm_flux=clean_f,
            norm_err=clean_e,
            config=cfg,
        )

        step_logs.append(
            PreprocessingStepLog(
                step_index=4,
                operation="iterative_gap_aware_detrending",
                engine=engine,
                parameters={
                    "method": cfg.detrend_method,
                    "window_cadences": cfg.detrend_window_cadences,
                    "effective_window_cadences": eff_cadences,
                    "median_dt_seconds": round(eff_dt_days * 86400.0, 2),
                    "window_hours": cfg.detrend_window_hours,
                    "polyorder": cfg.detrend_polyorder,
                    "iterations": cfg.detrend_iterations,
                    "mask_sigma": cfg.detrend_mask_sigma,
                    "gap_threshold_days": cfg.gap_threshold_days,
                },
                input_count=len(clean_f),
                output_count=len(detrended_f),
                flagged_or_excluded=0,
                notes=(
                    f"Applied {cfg.detrend_method} continuum filter across segmented gaps "
                    f"(>{cfg.gap_threshold_days} d) with {cfg.detrend_iterations} transit-masking iterations."
                ),
                warnings=detrend_warnings,
            )
        )

        cdpp_cadences = max(2, int(round((6.5 / 24.0) / _median_dt_days(clean_t))))
        noise_metrics = step_noise_and_quality_analysis(
            total_raw_cadences=len(lc.time),
            raw_median_flux=baseline_flux,
            pre_detrend_flux=clean_f,
            processed_time=clean_t,
            processed_flux=detrended_f,
            gap_threshold_days=cfg.gap_threshold_days,
            is_ppm=(cfg.normalization_mode == "ppm"),
        )

        step_logs.append(
            PreprocessingStepLog(
                step_index=5,
                operation="noise_and_quality_analysis",
                engine=engine,
                parameters={"cdpp_window_cadences": cdpp_cadences},
                input_count=len(detrended_f),
                output_count=len(detrended_f),
                flagged_or_excluded=0,
                notes=(
                    f"CDPP 6.5hr improved from {noise_metrics.raw_cdpp_6_5hr_ppm} ppm "
                    f"to {noise_metrics.processed_cdpp_6_5hr_ppm} ppm "
                    f"({noise_metrics.noise_improvement_factor}x)."
                ),
            )
        )

        folded, transit_inspection = step_phase_fold_and_inspect(
            time=clean_t,
            flux=detrended_f,
            config=cfg,
        )

        if folded and transit_inspection:
            step_logs.append(
                PreprocessingStepLog(
                    step_index=6,
                    operation="phase_folding_and_transit_inspection",
                    engine=engine,
                    parameters={
                        "period_days": folded.period_days,
                        "epoch_bjd": folded.epoch_bjd,
                        "phase_bins": cfg.phase_bins,
                    },
                    input_count=len(clean_t),
                    output_count=len(folded.phase),
                    flagged_or_excluded=0,
                    notes=(
                        f"{transit_inspection.method}: depth={transit_inspection.depth_ppm} ppm, "
                        f"SNR={transit_inspection.snr}"
                    ),
                )
            )

        raw_sha = compute_sha256(source_fits_path) if source_fits_path.exists() else "in-memory"
        reproduce_cmd = self._build_reproduce_command(source_fits_path, cfg)

        result = PreprocessingResult(
            schema_version="1.0",
            source_fits_path=str(source_fits_path),
            source_filename=lc.filename,
            raw_source_sha256=raw_sha,
            target_name=lc.target_name or f"KIC {lc.kic_id}",
            kic_id=lc.kic_id,
            mission=lc.mission,
            quarter_or_sector=lc.quarter_or_sector,
            bjd_ref=lc.bjd_ref,
            processed_at_utc=datetime.now(timezone.utc).isoformat(),
            reproduce_command=reproduce_cmd,
            config=cfg,
            step_logs=step_logs,
            quality_report=quality_report,
            outlier_report=outlier_report,
            noise_metrics=noise_metrics,
            raw_time=lc.time,
            raw_normalized_flux=raw_norm_overlay,
            raw_status=raw_status,
            processed_time=clean_t,
            processed_flux=detrended_f,
            processed_flux_err=detrended_e,
            pre_detrend_flux=clean_f,
            trend_model=trend_model,
            phase_folded=folded,
            transit_inspection=transit_inspection,
        )

        if save_outputs:
            self._persist_processed_outputs(result)

        return result

    def run_on_fits(
        self,
        fits_path: Path,
        *,
        config: PreprocessingConfig | None = None,
        save_outputs: bool = True,
    ) -> PreprocessingResult:
        resolved = fits_path.resolve()
        raw_root = self.settings.raw_dir.resolve()
        if not str(resolved).startswith(str(raw_root) + "/"):
            raise DataValidationError(
                f"Source FITS file must reside inside raw directory ({raw_root})"
            )
        lc = parse_lightcurve_fits(
            resolved, prefer_astropy=(self.settings.default_engine != "python-fits")
        )
        return self.run_on_lightcurve(
            lc, source_fits_path=resolved, config=config, save_outputs=save_outputs
        )

    def _persist_processed_outputs(self, result: PreprocessingResult) -> None:
        proc_root = self.settings.processed_dir.resolve()
        proc_root.mkdir(parents=True, exist_ok=True)
        mission_clean = "".join(
            c for c in result.mission.lower() if c.isalnum() or c in ("_", "-")
        ) or "kepler"
        slug_raw = f"kic_{result.kic_id}" if result.kic_id else result.target_name.lower()
        slug_clean = "".join(c for c in slug_raw if c.isalnum() or c in ("_", "-")).strip("_") or "target"

        out_dir = safe_resolve_within(proc_root, mission_clean, slug_clean)
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(result.source_filename).stem
        cfg_hash = result.config.config_hash()
        data_path = safe_resolve_within(out_dir, f"{stem}_{cfg_hash}.processed.json")
        manifest_path = safe_resolve_within(out_dir, f"{stem}_{cfg_hash}.manifest.json")

        data_payload: dict[str, Any] = {
            "schema_version": result.schema_version,
            "source_filename": result.source_filename,
            "raw_source_sha256": result.raw_source_sha256,
            "config_hash": cfg_hash,
            "processed_time": result.processed_time,
            "processed_flux": result.processed_flux,
            "processed_flux_err": result.processed_flux_err,
            "pre_detrend_flux": result.pre_detrend_flux,
            "trend_model": result.trend_model,
            "phase_folded": result.phase_folded.to_dict() if result.phase_folded else None,
        }
        data_path.write_text(json.dumps(data_payload), encoding="utf-8")

        manifest_payload = result.to_dict(max_points=0)
        for arr_key in (
            "raw_time",
            "raw_normalized_flux",
            "raw_status",
            "processed_time",
            "processed_flux",
            "processed_flux_err",
            "pre_detrend_flux",
            "trend_model",
            "phase_folded",
        ):
            manifest_payload.pop(arr_key, None)
        manifest_payload["processed_data_path"] = str(data_path)
        manifest_payload["manifest_path"] = str(manifest_path)

        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        result.processed_data_path = str(data_path)
        result.manifest_path = str(manifest_path)

    @staticmethod
    def _build_reproduce_command(source_fits_path: Path, cfg: PreprocessingConfig) -> str:
        parts = [
            "PYTHONPATH=exo-scan/backend python3 -m app.cli preprocess",
            f'"{source_fits_path}"',
            f"--channel {cfg.flux_channel}",
            f"--quality-mask {cfg.quality_mask_mode}",
            f"--norm {cfg.normalization_mode}",
            f"--sigma-upper {cfg.sigma_upper}",
            f"--detrend {cfg.detrend_method}",
            f"--window {cfg.detrend_window_cadences}",
        ]
        if cfg.period_days is not None:
            parts.append(f"--period {cfg.period_days}")
        if cfg.epoch_bjd is not None:
            parts.append(f"--epoch {cfg.epoch_bjd}")
        return " ".join(parts)
