import type {
  CandidatesApiResponse,
  DetectionAnalysisPayload,
  DetectionJobStatus,
  ExperimentsApiResponse,
  HealthStatus,
  LightCurveApiResponse,
  MlPredictionResult,
  ModelArtifactSummary,
  ProvenanceRecord,
  SeedTarget,
  TargetDetailResponse,
  TargetSearchResponse,
} from '../types/exoscan';

export class ApiClientError extends Error {
  status: number;
  code: string;

  constructor(message: string, status = 500, code = 'API_ERROR') {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
  }
}

const API_BASE = ((import.meta.env.VITE_API_URL as string | undefined) ?? '').trim().replace(/\/+$/, '');

function apiUrl(path: string): string {
  return API_BASE ? `${API_BASE}${path}` : path;
}

async function requestJson<T>(
  url: string,
  init?: RequestInit & { timeoutMs?: number },
): Promise<T> {
  const { timeoutMs = 45_000, ...fetchInit } = init ?? {};
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(apiUrl(url), { ...fetchInit, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiClientError(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s.`,
        504,
        'CLIENT_TIMEOUT',
      );
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
  const text = await res.text();
  let data: Record<string, unknown> = {};
  try {
    data = text ? (JSON.parse(text) as Record<string, unknown>) : {};
  } catch {
    throw new ApiClientError(`Invalid JSON response (${res.status})`, res.status);
  }

  if (!res.ok || data.error) {
    const errObj = data.error;
    const msg =
      typeof errObj === 'string'
        ? errObj
        : errObj && typeof errObj === 'object' && 'message' in errObj
          ? String((errObj as { message: unknown }).message)
          : `Request failed with status ${res.status}`;
    const code =
      errObj && typeof errObj === 'object' && 'code' in errObj
        ? String((errObj as { code: unknown }).code)
        : `HTTP_${res.status}`;
    throw new ApiClientError(msg, res.status, code);
  }

  return data as unknown as T;
}

export async function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>('/health');
}

export async function fetchSeedTargets(): Promise<SeedTarget[]> {
  const res = await requestJson<{ seeds: SeedTarget[] }>('/api/acquisition/seeds');
  return res.seeds ?? [];
}

export async function fetchCachedObservations(): Promise<ProvenanceRecord[]> {
  const res = await requestJson<{ cached: ProvenanceRecord[] }>('/api/acquisition/cache');
  return res.cached ?? [];
}

export async function searchTargets(query: string, limit = 15): Promise<TargetSearchResponse> {
  const params = new URLSearchParams({ q: query.trim(), limit: String(limit) });
  return requestJson<TargetSearchResponse>(`/api/targets/search?${params.toString()}`);
}

export async function fetchTargetDetail(
  targetId: string,
  includeProducts = true,
): Promise<TargetDetailResponse> {
  const params = new URLSearchParams({ include_products: String(includeProducts) });
  return requestJson<TargetDetailResponse>(
    `/api/targets/${encodeURIComponent(targetId)}?${params.toString()}`,
  );
}

export async function fetchTargetLightcurve(
  targetId: string,
  opts?: {
    mission?: 'Kepler' | 'K2' | 'TESS';
    cadence?: 'long' | 'short' | 'any';
    productFilename?: string;
    maxPoints?: number;
    forceRefresh?: boolean;
  },
): Promise<LightCurveApiResponse> {
  const params = new URLSearchParams({
    mission: opts?.mission ?? 'Kepler',
    cadence: opts?.cadence ?? 'long',
    max_points: String(opts?.maxPoints ?? 3000),
    force_refresh: String(opts?.forceRefresh ?? false),
  });
  if (opts?.productFilename) params.set('product_filename', opts.productFilename);
  return requestJson<LightCurveApiResponse>(
    `/api/lightcurves/${encodeURIComponent(targetId)}?${params.toString()}`,
  );
}

export interface DetectionRequestParams {
  target_id: string;
  mission?: 'Kepler' | 'K2' | 'TESS';
  cadence?: 'long' | 'short' | 'any';
  product_filename?: string;
  flux_channel?: 'pdcsap' | 'sap';
  quality_mask_mode?: 'default' | 'hard' | 'hardest' | 'none';
  normalization_mode?: 'median' | 'mean' | 'ppm';
  detrend_method?: 'savgol' | 'running_median' | 'none';
  detrend_window_cadences?: number;
  detrend_window_hours?: number | null;
  sigma_upper?: number;
  sigma_lower?: number | null;
  protect_coherent_dips?: boolean;
  period_days?: number | null;
  epoch_bjd?: number | null;
  transit_duration_hours?: number | null;
  run_bls_search?: boolean;
  max_points?: number;
  force_refresh?: boolean;
  async_mode?: boolean;
  ml_model_name?: 'logistic_regression' | 'random_forest' | 'xgboost';
  ml_run_id?: string;
}

export interface DetectionProgressUpdate {
  stage: string;
  percent: number;
  detail: string | null;
}

export async function submitDetectionAnalysis(
  params: DetectionRequestParams,
  onProgress?: (update: DetectionProgressUpdate) => void,
): Promise<DetectionAnalysisPayload> {
  const controller = new AbortController();
  const submitTimer = setTimeout(() => controller.abort(), 30_000);
  let res: Response;
  try {
    res = await fetch(apiUrl('/api/detection/analyze'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...params, async_mode: true }),
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiClientError('Timed out submitting detection analysis job.', 504, 'CLIENT_TIMEOUT');
    }
    throw err;
  } finally {
    clearTimeout(submitTimer);
  }

  const body = (await res.json()) as Omit<DetectionJobStatus, 'error'> & {
    result?: DetectionAnalysisPayload;
    error?: { message?: string; code?: string } | string | null;
  };

  if (!res.ok) {
    const errVal = body.error;
    const msg =
      typeof errVal === 'string'
        ? errVal
        : errVal && typeof errVal === 'object' && 'message' in errVal
          ? String(errVal.message ?? `Analysis request failed (${res.status})`)
          : `Analysis request failed (${res.status})`;
    const code =
      errVal && typeof errVal === 'object' && 'code' in errVal
        ? String(errVal.code ?? `HTTP_${res.status}`)
        : `HTTP_${res.status}`;
    throw new ApiClientError(msg, res.status, code);
  }

  if (onProgress && body.progress_stage) {
    onProgress({
      stage: body.progress_stage,
      percent: body.progress_percent ?? 0,
      detail: body.progress_detail ?? null,
    });
  }

  if (res.status === 200 && body.result) {
    return body.result;
  }

  const jobId = body.job_id;
  if (!jobId) {
    throw new ApiClientError('Missing job identifier from analysis endpoint.', 500);
  }

  for (let attempt = 0; attempt < 240; attempt += 1) {
    await new Promise((r) => setTimeout(r, attempt < 15 ? 400 : 800));
    const statusPayload = await requestJson<DetectionJobStatus>(
      `/api/detection/jobs/${encodeURIComponent(jobId)}`,
      { timeoutMs: 15_000 },
    );
    if (onProgress && statusPayload.progress_stage) {
      onProgress({
        stage: statusPayload.progress_stage,
        percent: statusPayload.progress_percent ?? 0,
        detail: statusPayload.progress_detail ?? null,
      });
    }
    if (statusPayload.status === 'completed' && statusPayload.result) {
      return statusPayload.result;
    }
    if (statusPayload.status === 'failed') {
      throw new ApiClientError(
        statusPayload.error ?? 'Detection analysis failed.',
        statusPayload.error_status_code ?? 500,
        statusPayload.error_code ?? 'ANALYSIS_JOB_FAILED',
      );
    }
  }

  throw new ApiClientError('Detection analysis timed out while downloading/processing.', 504, 'REQUEST_TIMEOUT');
}

export async function fetchCandidates(opts: {
  disposition?: 'ALL' | 'CANDIDATE' | 'CONFIRMED' | 'FALSE POSITIVE';
  minSnr?: number | null;
  maxPeriod?: number | null;
  limit?: number;
  offset?: number;
}): Promise<CandidatesApiResponse> {
  const params = new URLSearchParams({
    disposition: opts.disposition ?? 'ALL',
    limit: String(opts.limit ?? 100),
    offset: String(opts.offset ?? 0),
  });
  if (opts.minSnr !== undefined && opts.minSnr !== null) {
    params.set('min_snr', String(opts.minSnr));
  }
  if (opts.maxPeriod !== undefined && opts.maxPeriod !== null) {
    params.set('max_period', String(opts.maxPeriod));
  }
  return requestJson<CandidatesApiResponse>(`/api/candidates?${params.toString()}`);
}

export async function fetchModels(runId = 'latest'): Promise<{
  run_id: string;
  count: number;
  calibration_disclaimer: string;
  models: ModelArtifactSummary[];
}> {
  return requestJson(`/api/models?run_id=${encodeURIComponent(runId)}`);
}

export async function fetchExperiments(runId = 'latest'): Promise<ExperimentsApiResponse> {
  return requestJson<ExperimentsApiResponse>(`/api/experiments?run_id=${encodeURIComponent(runId)}`);
}

export async function runPrediction(payload: {
  model_name: 'logistic_regression' | 'random_forest' | 'xgboost' | 'cnn_1d';
  run_id?: string;
  target_id?: string;
  kepoi_name?: string;
  features?: Record<string, number | null>;
  lightcurve_channels?: number[][];
  feature_track?: 'auto' | 'catalog' | 'bls_photometric';
  mission_hint?: string | null;
}): Promise<MlPredictionResult> {
  return requestJson<MlPredictionResult>('/api/predictions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ run_id: 'latest', ...payload }),
  });
}
