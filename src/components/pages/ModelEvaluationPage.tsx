import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { AlertTriangle, BarChart3, Cpu, Globe2, Play, RefreshCw } from 'lucide-react';
import { runPrediction } from '../../lib/api';
import type {
  MlEvaluationReport,
  MlModelReport,
  MlPredictionResult,
  ModelArtifactSummary,
} from '../../types/exoscan';
import PlotlyMlCharts from '../PlotlyMlCharts';
import PlotlyFeatureImportance from '../charts/PlotlyFeatureImportance';
import { EmptyState, ErrorBanner, LoadingState, MetricTile, ProvenanceStrip } from '../ui/DataStates';

export type ModelEvalTab = 'vetting' | 'benchmarks' | 'tess';

interface ModelEvaluationPageProps {
  initialTab?: ModelEvalTab;
  models: ModelArtifactSummary[];
  availableRuns: string[];
  selectedRunId: string;
  mlReport: MlEvaluationReport | null;
  initialKepoiOrTarget: string;
  queuedCnnChannels: { targetId: string; channels: number[][] } | null;
  queuedExtractedFeatures?: {
    targetId: string;
    features: Record<string, number | null>;
    preferredModel?: 'random_forest' | 'xgboost' | 'logistic_regression';
  } | null;
  loadingExperiments: boolean;
  mlError?: string | null;
  onSelectRun: (runId: string) => void;
  onRetrainRun: () => void;
  retraining: boolean;
  onLogActivity: (action: string, target: string, detail: string, sourceKind: 'ML Artifact') => void;
}

export default function ModelEvaluationPage({
  initialTab = 'vetting',
  models,
  availableRuns,
  selectedRunId,
  mlReport,
  initialKepoiOrTarget,
  queuedCnnChannels,
  queuedExtractedFeatures,
  loadingExperiments,
  mlError = null,
  onSelectRun,
  onRetrainRun,
  retraining,
  onLogActivity,
}: ModelEvaluationPageProps) {
  const [activeTab, setActiveTab] = useState<ModelEvalTab>(initialTab);
  const [selectedModel, setSelectedModel] = useState<
    'random_forest' | 'xgboost' | 'logistic_regression' | 'cnn_1d'
  >(
    queuedExtractedFeatures?.preferredModel
      ? queuedExtractedFeatures.preferredModel
      : queuedCnnChannels
        ? 'cnn_1d'
        : 'random_forest',
  );
  const [targetInput, setTargetInput] = useState(
    queuedCnnChannels?.targetId ||
      queuedExtractedFeatures?.targetId ||
      initialKepoiOrTarget ||
      'K00072.01',
  );
  const [useQueuedChannels, setUseQueuedChannels] = useState<boolean>(Boolean(queuedCnnChannels));
  const [useQueuedFeatures, setUseQueuedFeatures] = useState<boolean>(Boolean(queuedExtractedFeatures));
  const [prediction, setPrediction] = useState<MlPredictionResult | null>(null);
  const [loadingPred, setLoadingPred] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [benchmarkTrack, setBenchmarkTrack] = useState<'catalog' | 'bls_photometric'>('bls_photometric');

  useEffect(() => {
    setActiveTab(initialTab);
  }, [initialTab]);

  useEffect(() => {
    if (queuedCnnChannels) {
      setTargetInput(queuedCnnChannels.targetId);
      setUseQueuedChannels(true);
      setSelectedModel('cnn_1d');
    } else if (queuedExtractedFeatures) {
      setTargetInput(queuedExtractedFeatures.targetId);
      setUseQueuedFeatures(true);
      if (queuedExtractedFeatures.preferredModel) {
        setSelectedModel(queuedExtractedFeatures.preferredModel);
      }
    } else if (initialKepoiOrTarget) {
      setTargetInput(initialKepoiOrTarget);
    }
  }, [queuedCnnChannels, queuedExtractedFeatures, initialKepoiOrTarget]);

  const combinedModelReports = useMemo(() => {
    const map: Record<string, MlModelReport> = {};
    if (benchmarkTrack === 'bls_photometric' && mlReport?.bls_photometric_track?.models) {
      Object.assign(map, mlReport.bls_photometric_track.models);
    } else if (mlReport?.tabular_catalog_track?.models) {
      Object.assign(map, mlReport.tabular_catalog_track.models);
    }
    if (mlReport?.lightcurve_cnn_track?.models?.cnn_1d) {
      map.cnn_1d = mlReport.lightcurve_cnn_track.models.cnn_1d;
    }
    return map;
  }, [mlReport, benchmarkTrack]);

  const activeReport = combinedModelReports[selectedModel] ?? null;

  const handlePredict = async (e: FormEvent) => {
    e.preventDefault();
    setLoadingPred(true);
    setError(null);
    try {
      const clean = targetInput.trim();
      const isKepoi = /^K\d{5}\.\d{2}$/i.test(clean);
      const res = await runPrediction({
        model_name: selectedModel,
        run_id: mlReport?.run_id ?? 'latest',
        ...(selectedModel === 'cnn_1d' && useQueuedChannels && queuedCnnChannels
          ? {
              target_id: queuedCnnChannels.targetId,
              lightcurve_channels: queuedCnnChannels.channels,
            }
          : selectedModel !== 'cnn_1d' && useQueuedFeatures && queuedExtractedFeatures
            ? {
                target_id: queuedExtractedFeatures.targetId,
                features: queuedExtractedFeatures.features,
              }
            : isKepoi
              ? { kepoi_name: clean.toUpperCase() }
              : { target_id: clean }),
      });
      setPrediction(res);
      onLogActivity(
        'ML Transit Triage',
        res.kepoi_name || res.target_identifier || 'Custom Input',
        `${res.model_name} · Score=${res.ranking_score.toFixed(4)} (${res.predicted_label})`,
        'ML Artifact',
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference failed.');
    } finally {
      setLoadingPred(false);
    }
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--exo-border)] pb-6">
        <div className="space-y-2 max-w-3xl">
          <ProvenanceStrip
            sourceType="Trained ML Artifact"
            sourceDetail={`Run ${mlReport?.run_id ?? 'latest'} · Star-grouped hold-out benchmark`}
            extra="Uncalibrated cohort-conditioned ranking scores"
          />
          <h1 className="font-display text-3xl font-bold tracking-tight text-[var(--exo-text)] [text-wrap:balance]">
            Model Evaluation &amp; Transit Triage
          </h1>
          <p className="text-sm leading-relaxed text-[var(--exo-text-secondary)]">
            Execute live transit vetting against saved weights, audit Platt probability recalibration and bootstrap confidence intervals, and inspect zero-shot cross-mission Kepler → TESS transfer.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {availableRuns.length > 0 && (
            <select
              aria-label="Select experiment run"
              value={selectedRunId}
              onChange={(e) => onSelectRun(e.target.value)}
              className="exo-input px-3 py-2 font-mono-tabular text-xs"
            >
              {availableRuns.map((run) => (
                <option key={run} value={run}>
                  Run: {run}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            onClick={onRetrainRun}
            disabled={retraining}
            className="flex items-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3.5 py-2 text-xs font-medium text-[var(--exo-text)] hover:border-[var(--exo-accent)] disabled:opacity-50 whitespace-nowrap"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${retraining ? 'animate-spin' : ''}`} aria-hidden="true" />
            <span>{retraining ? 'Re-Running…' : 'Re-Run KOI Benchmark'}</span>
          </button>
        </div>
      </div>

      {/* Mode Tabs */}
      <div className="flex flex-wrap border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-1 w-fit text-xs">
        <button
          type="button"
          onClick={() => setActiveTab('vetting')}
          className={`inline-flex items-center gap-1.5 px-4 py-2 whitespace-nowrap transition-colors ${
            activeTab === 'vetting'
              ? 'bg-[var(--exo-surface)] font-semibold text-[var(--exo-accent)]'
              : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
          }`}
        >
          <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Live Target Vetting</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('benchmarks')}
          className={`inline-flex items-center gap-1.5 px-4 py-2 whitespace-nowrap transition-colors ${
            activeTab === 'benchmarks'
              ? 'bg-[var(--exo-surface)] font-semibold text-[var(--exo-accent)]'
              : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
          }`}
        >
          <BarChart3 className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Benchmarks &amp; Calibration</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('tess')}
          className={`inline-flex items-center gap-1.5 px-4 py-2 whitespace-nowrap transition-colors ${
            activeTab === 'tess'
              ? 'bg-[var(--exo-surface)] font-semibold text-[var(--exo-accent)]'
              : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
          }`}
        >
          <Globe2 className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Cross-Mission TESS</span>
        </button>
      </div>

      {mlError && <ErrorBanner message={mlError} />}
      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}
      {loadingExperiments && !mlReport && (
        <LoadingState
          title="Loading ML artifact registry & evaluation report"
          detail="Fetching saved model weights, Platt calibration coefficients, and hold-out test benchmark metrics."
        />
      )}

      {/* TAB 1: LIVE TARGET VETTING */}
      {activeTab === 'vetting' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12 items-start">
            <form onSubmit={handlePredict} className="observatory-panel xl:col-span-5 p-5 space-y-4">
              <div className="flex items-center gap-2 border-b border-[var(--exo-border)] pb-3 text-sm font-semibold text-[var(--exo-text)]">
                <Cpu className="h-4 w-4 text-amber-700 dark:text-amber-400" aria-hidden="true" />
                <span>Select Saved Model &amp; Execute Inference</span>
              </div>

              <fieldset className="space-y-2">
                <legend className="text-xs font-medium text-[var(--exo-text-secondary)]">
                  Saved Artifacts (Run {mlReport?.run_id ?? 'latest'})
                </legend>
                {models.length > 0 ? (
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {models.map((m) => {
                      const active = selectedModel === m.model_name;
                      return (
                        <button
                          key={m.model_name}
                          type="button"
                          disabled={!m.ready_for_inference}
                          onClick={() =>
                            setSelectedModel(
                              m.model_name as
                                | 'random_forest'
                                | 'xgboost'
                                | 'logistic_regression'
                                | 'cnn_1d',
                            )
                          }
                          className={`border p-3 text-left transition-colors ${
                            !m.ready_for_inference
                              ? 'border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-muted)] cursor-not-allowed'
                              : active
                                ? 'border-[var(--exo-accent)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text)]'
                                : 'border-[var(--exo-border)] bg-[var(--exo-surface)] text-[var(--exo-text-secondary)] hover:border-[var(--exo-accent)] hover:text-[var(--exo-text)]'
                          }`}
                        >
                          <div className="text-xs font-semibold">{m.display_name}</div>
                          <div className="font-mono-tabular mt-1 text-[11px] text-[var(--exo-text-secondary)]">
                            {m.ready_for_inference
                              ? `Val PR-AUC: ${m.validation_pr_auc !== null ? m.validation_pr_auc.toFixed(3) : '—'}`
                              : 'Artifact missing'}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <div className="border border-amber-600/40 bg-amber-50 px-3 py-3 text-xs text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/15 dark:text-amber-200">
                    No trained model artifacts are currently available for run{' '}
                    <span className="font-mono-tabular">{mlReport?.run_id ?? 'latest'}</span>.
                  </div>
                )}
              </fieldset>

              <div className="space-y-1.5">
                <label htmlFor="ai-target-input" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
                  KOI Name or Star Identifier
                </label>
                <input
                  id="ai-target-input"
                  type="text"
                  value={targetInput}
                  onChange={(e) => setTargetInput(e.target.value)}
                  placeholder="e.g. K00072.01, K00008.01, Kepler-10"
                  className="exo-input w-full px-3 py-2 font-mono-tabular text-xs"
                />
              </div>

              {selectedModel === 'cnn_1d' && queuedCnnChannels && (
                <label className="flex items-center gap-2 text-xs text-amber-700 dark:text-amber-200">
                  <input
                    type="checkbox"
                    checked={useQueuedChannels}
                    onChange={(e) => setUseQueuedChannels(e.target.checked)}
                    className="accent-amber-600 dark:accent-amber-400"
                  />
                  <span>
                    Use preprocessed 3-channel views from Signal Analysis ({queuedCnnChannels.targetId})
                  </span>
                </label>
              )}

              {selectedModel !== 'cnn_1d' && queuedExtractedFeatures && (
                <label className="flex items-center gap-2 text-xs text-[var(--exo-text)]">
                  <input
                    type="checkbox"
                    checked={useQueuedFeatures}
                    onChange={(e) => setUseQueuedFeatures(e.target.checked)}
                    className="accent-black dark:accent-white"
                  />
                  <span>
                    Use BLS-extracted physical features from Signal Analysis ({queuedExtractedFeatures.targetId})
                  </span>
                </label>
              )}

              <button
                type="submit"
                disabled={loadingPred || !models.some((m) => m.ready_for_inference)}
                className="flex w-full items-center justify-center gap-2 bg-[var(--exo-accent)] px-4 py-2.5 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)] disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{loadingPred ? 'Executing Inference…' : 'Score Target'}</span>
              </button>
            </form>

            <div className="xl:col-span-7 space-y-4">
              {!prediction && !loadingPred && (
                <EmptyState
                  title="No inference executed yet"
                  description="Select a trained model artifact and enter a Kepler Object of Interest (e.g. K00072.01) or host target to compute its ranking score from real saved model weights."
                />
              )}

              {loadingPred && (
                <LoadingState
                  title={`Running ${selectedModel} inference`}
                  detail="Resolving physical features or preprocessing light-curve views against saved model weights."
                />
              )}

              {prediction && !loadingPred && (
                <div className="observatory-panel p-5 space-y-5">
                  <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--exo-border)] pb-4">
                    <div>
                      <div className="text-xs text-[var(--exo-text-secondary)]">
                        {prediction.model_name} · {prediction.backend} · {prediction.input_source}
                      </div>
                      <h2 className="font-display mt-1 text-xl font-bold text-[var(--exo-text)]">
                        {prediction.predicted_label === 'CONFIRMED_LIKE_SIGNAL'
                          ? '● Confirmed-Like Transit Signal'
                          : '▲ False-Positive-Like Signal'}
                      </h2>
                    </div>

                    <div className="text-right">
                      <div className="text-xs text-[var(--exo-text-secondary)]">
                        Uncalibrated Ranking Score
                      </div>
                      <div className="font-mono-tabular text-2xl font-bold text-[var(--exo-accent)]">
                        {prediction.ranking_score.toFixed(4)}
                      </div>
                      <div className="font-mono-tabular text-[11px] text-[var(--exo-text-secondary)]">
                        Threshold: {prediction.operating_threshold.toFixed(4)}
                        {prediction.uncertainty?.platt_recalibrated_score != null &&
                          ` · Platt est: ${prediction.uncertainty.platt_recalibrated_score.toFixed(4)}`}
                      </div>
                    </div>
                  </div>

                  <div className="border border-amber-600/40 bg-amber-50 px-4 py-3 text-xs leading-relaxed text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/15 dark:text-amber-200">
                    <strong>Calibration &amp; Prevalence Notice ({prediction.is_calibrated_probability ? 'Platt' : 'Uncalibrated'}): </strong>
                    {prediction.calibration_disclaimer}
                  </div>

                  {prediction.uncertainty && (
                    <div className="border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-4 space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[var(--exo-text)]">
                          Uncertainty &amp; Preprocessing Parity Breakdown
                        </span>
                        <span
                          className={`font-mono-tabular text-[11px] font-semibold uppercase ${
                            prediction.uncertainty.confidence_tier === 'high'
                              ? 'text-emerald-700 dark:text-emerald-300'
                              : prediction.uncertainty.confidence_tier === 'moderate'
                                ? 'text-amber-700 dark:text-amber-300'
                                : 'text-rose-700 dark:text-rose-300'
                          }`}
                        >
                          Confidence: {prediction.uncertainty.confidence_tier}
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-xs">
                        <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-2">
                          <div className="text-[11px] text-[var(--exo-text-muted)]">Decision Margin</div>
                          <div className="font-mono-tabular text-[var(--exo-text)]">
                            ±{prediction.uncertainty.decision_margin.toFixed(4)}
                          </div>
                        </div>
                        <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-2">
                          <div className="text-[11px] text-[var(--exo-text-muted)]">Binary Entropy</div>
                          <div className="font-mono-tabular text-[var(--exo-text)]">
                            {prediction.uncertainty.binary_entropy_bits.toFixed(3)} bits
                          </div>
                        </div>
                        <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-2">
                          <div className="text-[11px] text-[var(--exo-text-muted)]">Completeness</div>
                          <div className="font-mono-tabular text-[var(--exo-text)]">
                            {(prediction.uncertainty.feature_completeness * 100).toFixed(0)}% (
                            {prediction.uncertainty.imputed_feature_count} imp.)
                          </div>
                        </div>
                        <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-2">
                          <div className="text-[11px] text-[var(--exo-text-muted)]">Parity Check</div>
                          <div className="font-mono-tabular text-[var(--exo-text)]">
                            {prediction.uncertainty.preprocessing_parity_verified
                              ? 'Verified'
                              : 'Split Fallback'}
                          </div>
                        </div>
                      </div>

                      {prediction.uncertainty.ensemble_agreement !== null &&
                        prediction.uncertainty.ensemble_ci95 && (
                          <div className="font-mono-tabular text-[11px] text-[var(--exo-accent)]">
                            Random Forest Ensemble ({prediction.uncertainty.n_estimators ?? '—'} trees):{' '}
                            {(prediction.uncertainty.ensemble_agreement * 100).toFixed(1)}% tree agreement · std{' '}
                            {prediction.uncertainty.ensemble_score_std?.toFixed(3) ?? '—'} · 95% CI [
                            {prediction.uncertainty.ensemble_ci95[0].toFixed(3)},{' '}
                            {prediction.uncertainty.ensemble_ci95[1].toFixed(3)}]
                          </div>
                        )}

                      {prediction.uncertainty.notes.length > 0 && (
                        <ul className="space-y-1 text-[11px] text-[var(--exo-text-secondary)]">
                          {prediction.uncertainty.notes.map((note, idx) => (
                            <li key={idx}>• {note}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}

                  <div>
                    <div className="mb-2 text-xs font-medium text-[var(--exo-text-secondary)]">
                      Input Observables Evaluated
                    </div>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-xs">
                      {Object.entries(prediction.features_used).map(([k, v]) => (
                        <div
                          key={k}
                          className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] px-2.5 py-2"
                        >
                          <div className="text-[11px] text-[var(--exo-text-muted)] truncate">{k}</div>
                          <div className="font-mono-tabular mt-0.5 text-[var(--exo-text)]">
                            {v !== null && v !== undefined ? Number(v).toPrecision(4) : 'imputed'}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {activeReport && (
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                  <MetricTile
                    label="Hold-Out PR-AUC"
                    value={activeReport.test_metrics.pr_auc.toFixed(3)}
                    delta={
                      activeReport.test_metrics.uncertainty_ci95.pr_auc
                        ? `95% CI [${activeReport.test_metrics.uncertainty_ci95.pr_auc.ci95_low.toFixed(3)}, ${activeReport.test_metrics.uncertainty_ci95.pr_auc.ci95_high.toFixed(3)}]`
                        : undefined
                    }
                    tone="cyan"
                  />
                  <MetricTile
                    label="Hold-Out F1"
                    value={activeReport.test_metrics.f1.toFixed(3)}
                    delta={
                      activeReport.test_metrics.uncertainty_ci95.f1
                        ? `95% CI [${activeReport.test_metrics.uncertainty_ci95.f1.ci95_low.toFixed(3)}, ${activeReport.test_metrics.uncertainty_ci95.f1.ci95_high.toFixed(3)}]`
                        : undefined
                    }
                    tone="amber"
                  />
                  <MetricTile
                    label="Precision / Recall"
                    value={`${activeReport.test_metrics.precision.toFixed(2)} / ${activeReport.test_metrics.recall.toFixed(2)}`}
                    delta={`ROC-AUC ${activeReport.test_metrics.roc_auc.toFixed(3)}`}
                  />
                  <MetricTile
                    label="Calibration (Brier / ECE)"
                    value={activeReport.test_metrics.calibration.brier_score.toFixed(3)}
                    delta={`ECE ${activeReport.test_metrics.calibration.ece.toFixed(3)}${
                      activeReport.test_metrics.platt_calibration
                        ? ` → Platt ${activeReport.test_metrics.platt_calibration.platt_test_calibration.ece.toFixed(3)}`
                        : ''
                    }`}
                  />
                </div>
              )}
            </div>
          </div>

          {activeReport && (
            <PlotlyFeatureImportance modelKey={selectedModel} modelReport={activeReport} />
          )}
        </div>
      )}

      {/* TAB 2: BENCHMARKS & CALIBRATION */}
      {activeTab === 'benchmarks' && mlReport && (
        <div className="space-y-8">
          <section className="space-y-4">
            <h2 className="font-display text-lg font-semibold text-[var(--exo-text)]">
              Dataset Splits &amp; Star-Grouped Leakage Prevention
            </h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricTile
                label="Training Split"
                value={String(mlReport.tabular_catalog_track.split_summary.train.total_kois)}
                unit="KOIs"
                delta={`${mlReport.tabular_catalog_track.split_summary.train.unique_stars} unique stars`}
                tone="cyan"
              />
              <MetricTile
                label="Validation Split"
                value={String(mlReport.tabular_catalog_track.split_summary.val.total_kois)}
                unit="KOIs"
                delta={`${mlReport.tabular_catalog_track.split_summary.val.unique_stars} unique stars`}
              />
              <MetricTile
                label="Hold-Out Test Split"
                value={String(mlReport.tabular_catalog_track.split_summary.test.total_kois)}
                unit="KOIs"
                delta={`${mlReport.tabular_catalog_track.split_summary.test.unique_stars} unique stars`}
                tone="amber"
              />
              <MetricTile
                label="Cross-Split Star Overlap"
                value={`${
                  mlReport.tabular_catalog_track.split_summary.star_overlap_train_test +
                  mlReport.tabular_catalog_track.split_summary.star_overlap_val_test
                }`}
                unit="stars"
                delta="Zero-leakage host grouping enforced"
                tone="emerald"
              />
            </div>
          </section>

          {/* Fair CNN vs Tabular Cohort Notice from Final Discrepancy Audit */}
          <div className="observatory-panel p-5 space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-amber-700 dark:text-amber-300">
              <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Fair Model Comparison Boundary (CNN Cohort vs. Full-Track Tabular)</span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--exo-text-secondary)]">
              The 1D-CNN holds out 32 Kepler MAST light curves across 30 host stars, whereas full-track tabular models train on all 7,328 KOIs (21 of those 30 stars fall into full-track train/validation). Direct comparison on the identical 32 test curves uses strictly star-disjoint cohort-matched models (<span className="font-mono-tabular text-[var(--exo-text)]">xgboost_cohort</span> PR-AUC <span className="font-mono-tabular text-[var(--exo-text)]">0.9496</span>; <span className="font-mono-tabular text-[var(--exo-text)]">logistic_regression_cohort</span> PR-AUC <span className="font-mono-tabular text-[var(--exo-text)]">0.9737</span>), never contaminated full-track weights.
            </p>
          </div>

          <section className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="font-display text-lg font-semibold text-[var(--exo-text)]">
                Kepler Hold-Out Test Benchmark Comparison
              </h2>
              {mlReport.bls_photometric_track && (
                <div className="flex border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setBenchmarkTrack('bls_photometric')}
                    className={`px-3 py-1 whitespace-nowrap ${
                      benchmarkTrack === 'bls_photometric'
                        ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                        : 'text-[var(--exo-text-secondary)]'
                    }`}
                  >
                    BLS Photometric Track (9 blind features)
                  </button>
                  <button
                    type="button"
                    onClick={() => setBenchmarkTrack('catalog')}
                    className={`px-3 py-1 whitespace-nowrap ${
                      benchmarkTrack === 'catalog'
                        ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                        : 'text-[var(--exo-text-secondary)]'
                    }`}
                  >
                    Catalog Track (11 KOI features)
                  </button>
                </div>
              )}
            </div>

            <div className="observatory-panel overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                  <tr>
                    <th scope="col" className="px-4 py-3 font-medium">Model</th>
                    <th scope="col" className="px-4 py-3 font-medium">Track / Representation</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">Precision</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">Recall</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">F1 Score</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">PR-AUC (95% CI)</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">Raw / Platt ECE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                  {Object.entries(combinedModelReports).map(([key, rep]) => {
                    const tm = rep.test_metrics;
                    const ci = tm.uncertainty_ci95.pr_auc;
                    const plattEce = tm.platt_calibration?.platt_test_calibration?.ece;
                    return (
                      <tr
                        key={key}
                        onClick={() =>
                          setSelectedModel(
                            key as 'random_forest' | 'xgboost' | 'logistic_regression' | 'cnn_1d',
                          )
                        }
                        className={`cursor-pointer transition-colors ${
                          selectedModel === key
                            ? 'bg-[var(--exo-surface-subtle)]'
                            : 'hover:bg-[var(--exo-surface-subtle)]/70'
                        }`}
                      >
                        <td className="px-4 py-3 font-semibold text-[var(--exo-text)]">
                          {rep.display_name}
                        </td>
                        <td className="px-4 py-3 text-[var(--exo-text-secondary)]">
                          {rep.input_representation ?? 'KOI Physical Observables'}
                        </td>
                        <td className="font-mono-tabular px-4 py-3 text-right text-[var(--exo-text)]">
                          {tm.precision.toFixed(3)}
                        </td>
                        <td className="font-mono-tabular px-4 py-3 text-right text-[var(--exo-text)]">
                          {tm.recall.toFixed(3)}
                        </td>
                        <td className="font-mono-tabular px-4 py-3 text-right text-[var(--exo-text)]">
                          {tm.f1.toFixed(3)}
                        </td>
                        <td className="font-mono-tabular px-4 py-3 text-right text-[var(--exo-accent)]">
                          {ci
                            ? `${tm.pr_auc.toFixed(3)} [${ci.ci95_low.toFixed(3)}–${ci.ci95_high.toFixed(3)}]`
                            : tm.pr_auc.toFixed(3)}
                        </td>
                        <td className="font-mono-tabular px-4 py-3 text-right text-[var(--exo-text-secondary)]">
                          {tm.calibration.ece.toFixed(3)}
                          {plattEce != null ? ` / ${plattEce.toFixed(3)}` : ''}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <PlotlyMlCharts
            tabularModels={
              benchmarkTrack === 'bls_photometric' && mlReport.bls_photometric_track
                ? mlReport.bls_photometric_track.models
                : mlReport.tabular_catalog_track.models
            }
            trackTitle={
              benchmarkTrack === 'bls_photometric'
                ? 'BLS Photometric Track Precision-Recall Curves (9 Shared Features)'
                : 'Catalog Track Precision-Recall Curves (11 Features)'
            }
            cnnLossHistory={mlReport.lightcurve_cnn_track.models.cnn_1d?.loss_history ?? []}
            sampleViews={mlReport.lightcurve_cnn_track.sample_views}
            report={mlReport}
          />
        </div>
      )}

      {/* TAB 3: CROSS-MISSION TESS */}
      {activeTab === 'tess' && (
        <div className="space-y-6">
          {mlReport?.cross_mission_tess_track ? (
            <>
              <div className="observatory-panel p-5 space-y-4">
                <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[var(--exo-border)] pb-3">
                  <div>
                    <h2 className="font-display text-lg font-semibold text-[var(--exo-text)]">
                      Zero-Shot Cross-Mission Generalization (Kepler → NASA TESS)
                    </h2>
                    <p className="text-xs text-[var(--exo-text-secondary)] mt-1">
                      Evaluates saved Kepler-trained BLS 9-feature models and PyTorch 1D-CNN without retraining on{' '}
                      {mlReport.cross_mission_tess_track.cohort_stats.total_clean_tois.toLocaleString()} non-Kepler TESS Objects of Interest.
                    </p>
                  </div>
                  <span className="font-mono-tabular text-xs text-amber-700 dark:text-amber-300">
                    {mlReport.cross_mission_tess_track.cohort_stats.kepler_spatial_overlap_excluded} Kepler spatial overlaps removed
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                  <MetricTile
                    label="Clean TESS TOIs"
                    value={mlReport.cross_mission_tess_track.cohort_stats.total_clean_tois.toLocaleString()}
                    delta="Out-of-distribution test"
                    tone="cyan"
                  />
                  <MetricTile
                    label="Confirmed + Known (CP+KP)"
                    value={(
                      mlReport.cross_mission_tess_track.cohort_stats.cp_count +
                      mlReport.cross_mission_tess_track.cohort_stats.kp_count
                    ).toLocaleString()}
                    delta={`${mlReport.cross_mission_tess_track.cohort_stats.cp_count} CP · ${mlReport.cross_mission_tess_track.cohort_stats.kp_count} KP`}
                    tone="emerald"
                  />
                  <MetricTile
                    label="False Positives + Alarms"
                    value={(
                      mlReport.cross_mission_tess_track.cohort_stats.fp_count +
                      mlReport.cross_mission_tess_track.cohort_stats.fa_count
                    ).toLocaleString()}
                    delta={`${mlReport.cross_mission_tess_track.cohort_stats.fp_count} FP · ${mlReport.cross_mission_tess_track.cohort_stats.fa_count} FA`}
                    tone="amber"
                  />
                  <MetricTile
                    label="FITS Curves Tested (CNN)"
                    value={
                      mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation
                        ? String(mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation.cohort_size)
                        : '—'
                    }
                    delta="TESS SPOC light curves"
                  />
                </div>

                <div className="overflow-x-auto border border-[var(--exo-border)]">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                      <tr>
                        <th scope="col" className="px-3 py-2.5 font-medium">Zero-Shot Model</th>
                        <th scope="col" className="px-3 py-2.5 font-medium text-right">Cohort</th>
                        <th scope="col" className="px-3 py-2.5 font-medium text-right">PR-AUC</th>
                        <th scope="col" className="px-3 py-2.5 font-medium text-right">ROC-AUC</th>
                        <th scope="col" className="px-3 py-2.5 font-medium text-right">F1</th>
                        <th scope="col" className="px-3 py-2.5 font-medium text-right">Brier / ECE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                      {Object.entries(
                        mlReport.cross_mission_tess_track.tabular_cross_mission_models,
                      ).map(([key, row]) => {
                        const m = row.cp_kp_vs_fp_fa;
                        return (
                          <tr key={key} className="hover:bg-[var(--exo-surface-subtle)]">
                            <td className="px-3 py-2.5 font-medium text-[var(--exo-text)]">
                              {row.display_name}
                            </td>
                            <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text-secondary)]">
                              TOI CP+KP vs FP+FA
                            </td>
                            <td className="font-mono-tabular px-3 py-2.5 text-right text-amber-700 dark:text-amber-300">
                              {m.pr_auc.toFixed(4)}
                            </td>
                            <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text)]">
                              {m.roc_auc.toFixed(4)}
                            </td>
                            <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text)]">
                              {m.f1.toFixed(4)}
                            </td>
                            <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text-secondary)]">
                              {m.calibration.brier_score.toFixed(3)} / {m.calibration.ece.toFixed(3)}
                            </td>
                          </tr>
                        );
                      })}
                      {mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation && (
                        <tr className="hover:bg-[var(--exo-surface-subtle)]">
                          <td className="px-3 py-2.5 font-medium text-[var(--exo-text)]">
                            Kepler 1D-CNN on TESS SPOC FITS
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text-secondary)]">
                            N=
                            {
                              mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation
                                .cohort_size
                            }{' '}
                            FITS
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-right text-amber-700 dark:text-amber-300">
                            {mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation.metrics.pr_auc.toFixed(
                              4,
                            )}
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text)]">
                            {mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation.metrics.roc_auc.toFixed(
                              4,
                            )}
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text)]">
                            {mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation.metrics.f1.toFixed(
                              4,
                            )}
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text-secondary)]">
                            {mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation.metrics.calibration.brier_score.toFixed(
                              3,
                            )}{' '}
                            /{' '}
                            {mlReport.cross_mission_tess_track.lightcurve_cnn_tess_evaluation.metrics.calibration.ece.toFixed(
                              3,
                            )}
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

              <PlotlyMlCharts
                tabularModels={mlReport.bls_photometric_track?.models ?? mlReport.tabular_catalog_track.models}
                trackTitle="BLS 9-Feature Baseline Reference (Kepler Hold-Out)"
                cnnLossHistory={mlReport.lightcurve_cnn_track.models.cnn_1d?.loss_history ?? []}
                sampleViews={mlReport.lightcurve_cnn_track.sample_views}
                report={mlReport}
              />
            </>
          ) : (
            <EmptyState
              title="Cross-mission TESS evaluation unavailable"
              description="Run or load an evaluation report containing the cross_mission_tess_track section."
            />
          )}
        </div>
      )}
    </div>
  );
}
