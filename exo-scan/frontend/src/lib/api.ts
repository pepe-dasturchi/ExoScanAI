export interface PlanetSummary {
  pl_name: string;
  hostname: string;
  pl_orbper_days: number | null;
  pl_rade_earth: number | null;
  pl_bmasse_earth: number | null;
  pl_eqt_k: number | null;
  disc_year: number | null;
  disc_facility: string | null;
}

export interface TargetResolution {
  query_identifier: string;
  canonical_name: string;
  kic_id: number | null;
  tic_id: number | null;
  mast_target_name: string | null;
  ra_deg: number | null;
  dec_deg: number | null;
  stellar_teff_k: number | null;
  stellar_radius_solar: number | null;
  stellar_mass_solar: number | null;
  distance_pc: number | null;
  resolver_source: string;
  target_slug: string;
  planets: PlanetSummary[];
}

export interface ProductFile {
  obsid: number;
  obs_id: string;
  mission: string;
  filename: string;
  data_uri: string;
  download_url: string;
  size_bytes: number;
  description: string;
  cadence_type: string;
  quarter_or_sector: number | null;
  t_min_mjd: number | null;
  t_max_mjd: number | null;
  t_exptime_sec: number | null;
  provenance_name: string;
  project: string;
  instrument_name: string;
}

export interface LightCurveData {
  filename: string;
  mission: string;
  target_name: string;
  kic_id: number | null;
  quarter_or_sector: number | null;
  bjd_ref: number | null;
  date_obs_utc: string | null;
  date_end_utc: string | null;
  flux_unit: string;
  time_unit: string;
  parser_engine: string;
  total_cadences: number;
  valid_cadences: number;
  missing_cadences: number;
  time: number[];
  pdcsap_flux: (number | null)[];
  pdcsap_flux_err: (number | null)[];
  sap_flux: (number | null)[];
  quality: number[];
}

export interface SeedTarget {
  identifier: string;
  kic_id: number;
  koi: string;
  mission: string;
  notes: string;
}

export interface KoiEntry {
  kepoi_name: string;
  kepid: number;
  koi_disposition: string;
  koi_period: number | null;
  koi_time0bk: number | null;
  koi_duration: number | null;
  koi_depth: number | null;
  koi_model_snr: number | null;
  koi_impact: number | null;
  koi_ror: number | null;
  koi_dor: number | null;
  koi_steff?: number | null;
  koi_kepmag?: number | null;
}

export interface DetectionAnalysisPayload {
  target: TargetResolution;
  download: { filename: string; cache_hit: boolean; provenance: Record<string, unknown> };
  preprocessing: {
    source_filename: string;
    raw_source_sha256: string;
    target_name: string;
    quarter_or_sector: number | null;
    bjd_ref: number | null;
    processed_time: number[];
    processed_flux: number[];
    pre_detrend_flux: number[];
    trend_model: number[];
    noise_metrics: {
      processed_cdpp_6_5hr_ppm: number;
      noise_improvement_factor: number;
    };
    phase_folded: {
      period_days: number;
      epoch_bjd: number;
      phase: number[];
      flux: number[];
      bin_centers: number[];
      bin_median_flux: number[];
      bin_std_err: number[];
    } | null;
    transit_inspection: {
      method: string;
      period_days: number;
      epoch_bjd: number;
      duration_hours: number;
      depth_ppm: number;
      depth_percent: number;
      snr: number;
      odd_even_diff_sigma: number | null;
      signal_detected: boolean;
      assessment_notes: string[];
      bls_periodogram?: {
        periods_days: number[];
        power: number[];
        best_period_days: number;
        best_power: number;
        engine?: string;
      } | null;
    } | null;
  };
  cnn_lightcurve_channels: number[][] | null;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const body = await res.json();
  if (!res.ok || body.error) {
    const errMsg =
      typeof body.error === "string"
        ? body.error
        : body.error?.message ?? body.detail ?? `Request failed (${res.status})`;
    throw new Error(errMsg);
  }
  return body as T;
}

export const getHealth = () =>
  fetchJson<{ status: string; ml_artifacts_ready: boolean; available_models: string[] }>(
    `${API_BASE}/health`,
  );

export async function getSeedTargets(): Promise<SeedTarget[]> {
  const data = await fetchJson<{ seed_targets: SeedTarget[] }>(
    `${API_BASE}/api/v1/acquisition/seed-targets`,
  );
  return data.seed_targets;
}

export const searchTargets = (q: string, limit = 12) =>
  fetchJson<{ query: string; count: number; results: Array<{ canonical_name: string; kic_id: number | null; planet_count: number }> }>(
    `${API_BASE}/api/targets/search?${new URLSearchParams({ q, limit: String(limit) })}`,
  );

export const getTargetDetail = (targetId: string) =>
  fetchJson<{ target: TargetResolution; koi_entries: KoiEntry[]; products: ProductFile[] }>(
    `${API_BASE}/api/targets/${encodeURIComponent(targetId)}?include_products=true`,
  );

export async function listObservations(target: string, mission = "Kepler", cadence = "long") {
  const params = new URLSearchParams({ target, mission, cadence });
  return fetchJson<{ target: TargetResolution; products: ProductFile[] }>(
    `${API_BASE}/api/v1/acquisition/observations?${params.toString()}`,
  );
}

export async function downloadObservation(
  target: string,
  productFilename?: string,
  mission = "Kepler",
  cadence = "long",
) {
  return fetchJson<{
    target: TargetResolution;
    downloads: Array<{ filename: string; cache_hit: boolean; provenance: Record<string, unknown> }>;
    lightcurve?: LightCurveData;
  }>(`${API_BASE}/api/v1/acquisition/download`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target,
      mission,
      cadence,
      max_files: 1,
      product_filename: productFilename ?? null,
      include_series: true,
      max_points: 2500,
    }),
  });
}

export async function runDetectionAnalysis(
  params: Record<string, unknown>,
  onStage?: (stage: string) => void,
): Promise<DetectionAnalysisPayload> {
  const res = await fetch(`${API_BASE}/api/detection/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...params, async_mode: true }),
  });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.error?.message ?? `Detection failed (${res.status})`);
  }
  if (res.status === 200 && body.preprocessing) {
    return body as DetectionAnalysisPayload;
  }
  const jobId = body.job_id as string;
  for (let i = 0; i < 240; i += 1) {
    await new Promise((r) => setTimeout(r, i < 10 ? 500 : 1000));
    const job = await fetchJson<{
      status: string;
      progress_stage?: string;
      result?: DetectionAnalysisPayload;
      error?: string;
    }>(`${API_BASE}/api/detection/jobs/${encodeURIComponent(jobId)}`);
    if (job.progress_stage && onStage) onStage(job.progress_stage);
    if (job.status === "completed" && job.result) return job.result;
    if (job.status === "failed") throw new Error(job.error ?? "Detection job failed");
  }
  throw new Error("Detection job timed out");
}

export const getCandidates = (disposition = "ALL", minSnr?: number | null, limit = 50, offset = 0) => {
  const qs = new URLSearchParams({ disposition, limit: String(limit), offset: String(offset) });
  if (minSnr !== undefined && minSnr !== null) qs.set("min_snr", String(minSnr));
  return fetchJson<{ candidates: KoiEntry[]; cached: boolean }>(`${API_BASE}/api/candidates?${qs}`);
};

export const getModels = (runId = "latest") =>
  fetchJson<{ models: Array<{ model_name: string; display_name: string; validation_pr_auc: number | null; operating_threshold: number | null }> }>(
    `${API_BASE}/api/models?run_id=${encodeURIComponent(runId)}`,
  );

export const getExperiments = (runId = "latest") =>
  fetchJson<{ available_runs: string[]; selected_run_id: string; report: Record<string, unknown> }>(
    `${API_BASE}/api/experiments?run_id=${encodeURIComponent(runId)}`,
  );

export const runPrediction = (payload: Record<string, unknown>) =>
  fetchJson<{
    model_name: string;
    ranking_score: number;
    operating_threshold: number;
    predicted_label: string;
    is_calibrated_probability: boolean;
    calibration_disclaimer: string;
    features_used: Record<string, number | null>;
  }>(`${API_BASE}/api/predictions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
