export interface SeedTarget {
  identifier: string;
  kic_id: number;
  koi: string;
  mission: string;
  notes: string;
}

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
  stellar_logg?: number | null;
  distance_pc: number | null;
  resolver_source: string;
  target_slug: string;
  planets: PlanetSummary[];
}

export interface ObservationSummary {
  obsid: number;
  obs_id: string;
  mission: string;
  target_name: string;
  t_min_mjd: number | null;
  t_max_mjd: number | null;
  t_exptime_sec: number | null;
  cadence_type: string;
  dataproduct_type: string;
  provenance_name: string;
  project: string;
  instrument_name: string;
  data_url: string | null;
  quarter_or_sector: number | null;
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

export interface ProvenanceRecord {
  schema_version: string;
  query_identifier: string;
  canonical_name: string;
  kic_id: number | null;
  tic_id: number | null;
  mast_target_name: string | null;
  ra_deg: number | null;
  dec_deg: number | null;
  mission: string;
  obsid: number;
  obs_id: string;
  filename: string;
  cadence_type: string;
  quarter_or_sector: number | null;
  t_min_mjd: number | null;
  t_max_mjd: number | null;
  t_exptime_sec: number | null;
  date_obs_utc: string | null;
  date_end_utc: string | null;
  bjd_ref: number | null;
  total_cadences: number;
  valid_cadences: number;
  missing_cadences: number;
  archive_source: string;
  provenance_name: string;
  project: string;
  instrument_name: string;
  mast_uri: string;
  source_url: string;
  local_fits_path: string;
  sha256: string;
  file_size_bytes: number;
  downloaded_at_utc: string;
  cache_hit: boolean;
  parser_engine: string;
  fits_headers: Record<string, unknown>;
  licensing_and_attribution: {
    policy: string;
    mast_acknowledgment: string;
    exoplanet_archive_acknowledgment: string;
    kepler_doi: string;
    tess_doi: string;
    exoplanet_archive_doi: string;
  };
}

export interface DownloadedObservation {
  filename: string;
  local_fits_path: string;
  provenance_path: string;
  cache_hit: boolean;
  provenance: ProvenanceRecord;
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

export interface RepoNode {
  name: string;
  path: string;
  type: 'dir' | 'file';
  children?: RepoNode[];
}

export interface PreprocessingStepLog {
  step_index: number;
  operation: string;
  engine: string;
  parameters: Record<string, unknown>;
  input_count: number;
  output_count: number;
  flagged_or_excluded: number;
  notes: string;
  warnings: string[];
}

export interface QualityFilterReport {
  total_raw_cadences: number;
  missing_time_count: number;
  missing_flux_count: number;
  nonpositive_flux_count: number;
  nonmonotonic_time_count: number;
  quality_flagged_count: number;
  valid_retained_count: number;
  bitmask_histogram: Record<string, number>;
  excluded_samples_preview: Array<Record<string, unknown>>;
}

export interface OutlierReport {
  evaluated_count: number;
  upper_outliers_flagged: number;
  lower_outliers_flagged: number;
  coherent_dips_protected: number;
  retained_after_outliers: number;
  flagged_points: Array<Record<string, unknown>>;
}

export interface NoiseQualityMetrics {
  raw_median_flux: number;
  raw_rms_ppm: number;
  raw_mad_ppm: number;
  raw_cdpp_6_5hr_ppm: number;
  processed_rms_ppm: number;
  processed_mad_ppm: number;
  processed_cdpp_6_5hr_ppm: number;
  noise_improvement_factor: number;
  retention_percent: number;
  time_span_days: number;
  num_data_gaps: number;
  max_gap_days: number;
}

export interface PhaseFoldedResult {
  period_days: number;
  epoch_bjd: number;
  phase: number[];
  flux: number[];
  bin_centers: number[];
  bin_median_flux: number[];
  bin_std_err: number[];
  bin_counts: number[];
}

export interface BlsPeriodogram {
  periods_days: number[];
  power: number[];
  best_period_days: number;
  best_power: number;
  engine?: string;
}

export interface TransitInspectionResult {
  method: string;
  period_days: number;
  epoch_bjd: number;
  duration_hours: number;
  depth_ppm: number;
  depth_percent: number;
  snr: number;
  in_transit_cadences: number;
  out_of_transit_cadences: number;
  odd_depth_ppm: number | null;
  even_depth_ppm: number | null;
  odd_even_diff_sigma: number | null;
  secondary_depth_ppm: number | null;
  signal_detected: boolean;
  assessment_notes: string[];
  bls_periodogram?: BlsPeriodogram | null;
}

export interface PreprocessingResult {
  schema_version: string;
  source_fits_path: string;
  source_filename: string;
  raw_source_sha256: string;
  target_name: string;
  kic_id: number | null;
  mission: string;
  quarter_or_sector: number | null;
  bjd_ref: number | null;
  processed_at_utc: string;
  reproduce_command: string;
  config: Record<string, unknown> & { config_hash: string; normalization_mode: string };
  step_logs: PreprocessingStepLog[];
  quality_report: QualityFilterReport;
  outlier_report: OutlierReport;
  noise_metrics: NoiseQualityMetrics;
  raw_time: number[];
  raw_normalized_flux: (number | null)[];
  raw_status: string[];
  processed_time: number[];
  processed_flux: number[];
  processed_flux_err: (number | null)[];
  pre_detrend_flux: number[];
  trend_model: number[];
  phase_folded: PhaseFoldedResult | null;
  transit_inspection: TransitInspectionResult | null;
  processed_data_path: string | null;
  manifest_path: string | null;
}

export interface MlSplitStats {
  total_kois: number;
  unique_stars: number;
  confirmed_pos: number;
  false_positive_neg: number;
  positive_rate: number;
}

export interface MlSplitSummary {
  train: MlSplitStats;
  val: MlSplitStats;
  test: MlSplitStats;
  star_overlap_train_val: number;
  star_overlap_train_test: number;
  star_overlap_val_test: number;
}

export interface MlMetricCI {
  mean: number;
  std: number;
  ci95_low: number;
  ci95_high: number;
}

export interface MlTestMetrics {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  pr_auc: number;
  roc_auc: number;
  confusion_matrix: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  };
  calibration: {
    brier_score: number;
    ece: number;
    log_loss?: number;
  };
  platt_calibration?: {
    coef: number;
    intercept: number;
    calibrated_threshold: number;
    raw_test_calibration: { brier_score: number; ece: number; log_loss?: number };
    platt_test_calibration: { brier_score: number; ece: number; log_loss?: number };
    platt_test_f1: number;
    platt_test_precision: number;
    platt_test_recall: number;
  } | null;
  uncertainty_ci95: {
    precision?: MlMetricCI;
    recall?: MlMetricCI;
    f1?: MlMetricCI;
    pr_auc?: MlMetricCI;
  };
  pr_curve: {
    precision: number[];
    recall: number[];
  };
}

export interface MlModelReport {
  display_name: string;
  backend: string;
  input_representation?: string;
  imbalance_strategy?: string;
  selected_hyperparameters?: Record<string, number | string>;
  validation_pr_auc?: number;
  loss_history?: number[];
  feature_weights?: Record<string, number>;
  feature_importances?: Record<string, number>;
  test_metrics: MlTestMetrics;
}

export interface MlSampleView {
  kepoi_name: string;
  kepid: number;
  label: number;
  source_fits: string;
  global_view: number[];
  local_view: number[];
  odd_even_diff: number[];
}

export interface MlEvaluationReport {
  schema_version: string;
  run_id: string;
  executed_at_utc: string;
  seed: number;
  reproduce_command: string;
  labeling_policy: {
    source_table: string;
    positive_label: { value: number; koi_disposition: string };
    negative_label: { value: number; koi_disposition: string };
    excluded_dispositions: string[];
    leakage_exclusions: string[];
    calibration_disclaimer: string;
  };
  dataset_manifest?: Record<string, Record<string, unknown>>;
  tabular_catalog_track: {
    split_summary: MlSplitSummary;
    feature_names?: string[];
    models: Record<string, MlModelReport>;
  };
  bls_photometric_track?: {
    split_summary: MlSplitSummary;
    feature_names?: string[];
    models: Record<string, MlModelReport>;
  };
  lightcurve_cnn_track: {
    split_summary: MlSplitSummary;
    sample_views: MlSampleView[];
    models: Record<string, MlModelReport>;
  };
  cross_mission_tess_track?: {
    labeling_policy: Record<string, unknown>;
    cohort_stats: {
      total_clean_tois: number;
      kepler_spatial_overlap_excluded: number;
      cp_count: number;
      kp_count: number;
      fp_count: number;
      fa_count: number;
    };
    feature_set: string[];
    tabular_cross_mission_models: Record<
      string,
      {
        display_name: string;
        cp_kp_vs_fp_fa: MlTestMetrics;
        cp_only_vs_fp_fa: MlTestMetrics;
      }
    >;
    lightcurve_cnn_tess_evaluation: {
      cohort_size: number;
      positive_count: number;
      negative_count: number;
      sample_sources: Array<{ toi: string; tic_id: number; label: number; fits: string }>;
      metrics: MlTestMetrics;
    } | null;
  };
  save_load_parity?: Record<string, number>;
  artifact_directory: string;
}

export interface KoiCandidateEntry {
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
  koi_slogg?: number | null;
  koi_srad?: number | null;
  koi_kepmag?: number | null;
}

export interface ModelArtifactSummary {
  model_name: string;
  display_name: string;
  run_id: string;
  backend: string;
  artifact_path: string;
  artifact_size_bytes: number;
  ready_for_inference: boolean;
  input_representation?: string | null;
  selected_hyperparameters?: Record<string, unknown>;
  operating_threshold: number | null;
  validation_pr_auc: number | null;
  test_metrics_summary?: Record<string, unknown>;
}

export interface PredictionUncertainty {
  decision_margin: number;
  binary_entropy_bits: number;
  confidence_tier: 'high' | 'moderate' | 'low';
  imputed_feature_count: number;
  imputed_features: string[];
  feature_completeness: number;
  ensemble_score_std: number | null;
  ensemble_ci95: number[] | null;
  ensemble_agreement: number | null;
  n_estimators: number | null;
  platt_recalibrated_score?: number | null;
  preprocessing_parity_verified: boolean;
  model_test_calibration?: {
    brier_score?: number;
    ece?: number;
    test_pr_auc_ci95?: [number | null, number | null];
  };
  notes: string[];
}

export interface MlPredictionResult {
  model_name: string;
  run_id: string;
  backend: string;
  target_identifier: string | null;
  kepoi_name: string | null;
  ranking_score: number;
  operating_threshold: number;
  predicted_label: 'CONFIRMED_LIKE_SIGNAL' | 'FALSE_POSITIVE_LIKE';
  predicted_class: number;
  is_calibrated_probability: boolean;
  calibration_disclaimer: string;
  input_source: string;
  features_used: Record<string, number | null>;
  artifact_path: string;
  uncertainty?: PredictionUncertainty;
}

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  timestamp_utc: string;
  ml_artifacts_ready: boolean;
  available_models: string[];
  cached_observations_count?: number;
}

export interface TargetSearchHit {
  canonical_name: string;
  kic_id: number | null;
  kepoi_names: string[];
  koi_dispositions: string[];
  planet_count: number;
  stellar_teff_k: number | null;
  stellar_radius_solar: number | null;
  source: string;
}

export interface TargetSearchResponse {
  query: string;
  count: number;
  cached: boolean;
  results: TargetSearchHit[];
}

export interface TargetDetailResponse {
  target: TargetResolution;
  koi_entries: KoiCandidateEntry[];
  observations: ObservationSummary[];
  products: ProductFile[];
  observations_error?: string | null;
  cached: boolean;
}

export interface LightCurveApiResponse {
  target: TargetResolution;
  cache_hit: boolean;
  provenance: ProvenanceRecord;
  lightcurve: LightCurveData;
  available_products: ProductFile[];
}

export interface DetectionMlClassification {
  status: 'completed' | 'unavailable' | 'skipped' | 'failed';
  run_id: string;
  tabular_model_name: string;
  cnn_preprocessing_parity: string | null;
  extracted_features: Record<string, number | null> | null;
  tabular_prediction: MlPredictionResult | null;
  cnn_prediction: MlPredictionResult | null;
  consensus: {
    models_agree: boolean;
    combined_mean_score: number;
    primary_label: string;
    tabular_label: string;
    cnn_label: string;
    signal_detected_by_bls: boolean;
  } | null;
  error: string | null;
}

export interface DetectionAnalysisPayload {
  target: TargetResolution;
  download: DownloadedObservation;
  preprocessing: PreprocessingResult;
  cnn_lightcurve_channels: number[][] | null;
  ml_classification?: DetectionMlClassification | null;
}

export interface DetectionJobStatus {
  job_id: string;
  job_type: string;
  target: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  created_at_utc: string;
  updated_at_utc: string;
  progress_stage: string | null;
  progress_percent?: number;
  progress_detail?: string | null;
  result: DetectionAnalysisPayload | null;
  error: string | null;
  error_code?: string | null;
  error_status_code?: number | null;
  metadata?: Record<string, unknown>;
}

export interface CandidatesApiResponse {
  disposition_filter: 'ALL' | 'CANDIDATE' | 'CONFIRMED' | 'FALSE POSITIVE';
  total_returned: number;
  limit: number;
  offset: number;
  cached: boolean;
  candidates: KoiCandidateEntry[];
}

export interface ExperimentsApiResponse {
  available_runs: string[];
  selected_run_id: string;
  report: MlEvaluationReport;
}

export interface ActivityEvent {
  id: string;
  timestampUtc: string;
  action: string;
  target: string;
  detail: string;
  sourceKind: 'NASA Archive' | 'Local Cache' | 'ML Artifact';
}



