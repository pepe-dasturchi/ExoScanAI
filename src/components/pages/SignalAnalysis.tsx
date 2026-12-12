import { useState, type FormEvent } from 'react';
import { AlertTriangle, CheckCircle2, Cpu, Database, Info, Play, SlidersHorizontal } from 'lucide-react';
import { submitDetectionAnalysis } from '../../lib/api';
import type { DetectionAnalysisPayload, MlPredictionResult } from '../../types/exoscan';
import PlotlyBeforeAfter from '../PlotlyBeforeAfter';
import PlotlyLightCurveWithMarkers from '../charts/PlotlyLightCurveWithMarkers';
import PlotlyPeriodogram from '../charts/PlotlyPeriodogram';
import PlotlyPhaseFold from '../charts/PlotlyPhaseFold';
import { EmptyState, ErrorBanner, LoadingState, MetricTile, ProvenanceStrip } from '../ui/DataStates';

interface SignalAnalysisProps {
  initialTargetId: string;
  initialProductFilename?: string;
  initialPeriodDays?: number | null;
  analysisResult: DetectionAnalysisPayload | null;
  onAnalysisComplete: (payload: DetectionAnalysisPayload) => void;
  onLogActivity: (action: string, target: string, detail: string, sourceKind: 'NASA Archive' | 'Local Cache') => void;
  onSendChannelsToCnn: (
    targetId: string,
    channels: number[][],
    extractedFeatures?: Record<string, number | null> | null,
    mlModelName?: 'logistic_regression' | 'random_forest' | 'xgboost',
  ) => void;
}

function PredictionSummaryCard({
  title,
  prediction,
}: {
  title: string;
  prediction: MlPredictionResult;
}) {
  const unc = prediction.uncertainty;
  const isConfirmedLike = prediction.predicted_label === 'CONFIRMED_LIKE_SIGNAL';

  return (
    <div className="border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-4 space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--exo-border-subtle)] pb-3">
        <div>
          <div className="text-[11px] uppercase tracking-wider text-[var(--exo-text-secondary)]">
            {title}
          </div>
          <div className="mt-0.5 text-sm font-semibold text-[var(--exo-text)]">
            {isConfirmedLike ? '● Confirmed-Like Signal' : '▲ False-Positive-Like Signal'}
          </div>
          <div className="font-mono-tabular mt-0.5 text-[11px] text-[var(--exo-text-secondary)]">
            {prediction.model_name} · {prediction.backend} · {prediction.input_source}
          </div>
        </div>
        <div className="text-right">
          <div className="text-[11px] text-[var(--exo-text-secondary)]">Uncalibrated Ranking Score</div>
          <div className="font-mono-tabular text-xl font-bold text-[var(--exo-accent)]">
            {prediction.ranking_score.toFixed(4)}
          </div>
          <div className="font-mono-tabular text-[11px] text-[var(--exo-text-secondary)]">
            Threshold {prediction.operating_threshold.toFixed(4)}
            {unc?.platt_recalibrated_score != null && ` · Platt ${unc.platt_recalibrated_score.toFixed(4)}`}
          </div>
        </div>
      </div>

      {unc && (
        <div className="space-y-2 text-xs">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-1.5">
              <div className="text-[11px] text-[var(--exo-text-muted)]">Confidence Tier</div>
              <div
                className={`font-mono-tabular font-semibold uppercase ${
                  unc.confidence_tier === 'high'
                    ? 'text-emerald-700 dark:text-emerald-300'
                    : unc.confidence_tier === 'moderate'
                      ? 'text-amber-700 dark:text-amber-300'
                      : 'text-rose-700 dark:text-rose-300'
                }`}
              >
                {unc.confidence_tier}
              </div>
            </div>
            <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-1.5">
              <div className="text-[11px] text-[var(--exo-text-muted)]">Margin / Entropy</div>
              <div className="font-mono-tabular text-[var(--exo-text)]">
                ±{unc.decision_margin.toFixed(3)} · {unc.binary_entropy_bits.toFixed(2)}b
              </div>
            </div>
            <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-1.5">
              <div className="text-[11px] text-[var(--exo-text-muted)]">Feature Completeness</div>
              <div className="font-mono-tabular text-[var(--exo-text)]">
                {(unc.feature_completeness * 100).toFixed(0)}% ({unc.imputed_feature_count} imputed)
              </div>
            </div>
            <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-2.5 py-1.5">
              <div className="text-[11px] text-[var(--exo-text-muted)]">Preproc. Parity</div>
              <div className="font-mono-tabular text-[var(--exo-text)]">
                {unc.preprocessing_parity_verified ? 'Verified' : 'Split Fallback'}
              </div>
            </div>
          </div>

          {unc.ensemble_agreement !== null && unc.ensemble_ci95 && (
            <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface)] px-3 py-2 font-mono-tabular text-[11px] text-[var(--exo-text)]">
              Ensemble ({unc.n_estimators ?? '—'} trees): {(unc.ensemble_agreement * 100).toFixed(1)}% agreement · std{' '}
              {unc.ensemble_score_std?.toFixed(3) ?? '—'} · 95% CI [{unc.ensemble_ci95[0].toFixed(3)},{' '}
              {unc.ensemble_ci95[1].toFixed(3)}]
            </div>
          )}

          {unc.imputed_features.length > 0 && (
            <div className="text-[11px] text-amber-700 dark:text-amber-300">
              Imputed from training-split medians: {unc.imputed_features.join(', ')}
            </div>
          )}

          {unc.notes.length > 0 && (
            <ul className="space-y-0.5 text-[11px] text-[var(--exo-text-secondary)]">
              {unc.notes.map((n, i) => (
                <li key={i}>• {n}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

export default function SignalAnalysis({
  initialTargetId,
  initialProductFilename,
  initialPeriodDays,
  analysisResult,
  onAnalysisComplete,
  onLogActivity,
  onSendChannelsToCnn,
}: SignalAnalysisProps) {
  const [targetId, setTargetId] = useState(initialTargetId || 'Kepler-10');
  const [mission, setMission] = useState<'Kepler' | 'K2' | 'TESS'>('Kepler');
  const [cadence, setCadence] = useState<'long' | 'short' | 'any'>('long');
  const [fluxChannel, setFluxChannel] = useState<'pdcsap' | 'sap'>('pdcsap');
  const [qualityMask, setQualityMask] = useState<'default' | 'hard' | 'hardest' | 'none'>('default');
  const [detrendMethod, setDetrendMethod] = useState<'savgol' | 'running_median' | 'none'>('savgol');
  const [windowCadences, setWindowCadences] = useState<number>(101);
  const [sigmaUpper, setSigmaUpper] = useState<number>(4.5);
  const [protectDips, setProtectDips] = useState<boolean>(true);
  const [periodInput, setPeriodInput] = useState<string>(
    initialPeriodDays ? initialPeriodDays.toFixed(6) : '',
  );
  const [runBls, setRunBls] = useState<boolean>(true);
  const [mlModelName, setMlModelName] = useState<'random_forest' | 'xgboost' | 'logistic_regression'>(
    'random_forest',
  );
  const [showMarkers, setShowMarkers] = useState<boolean>(true);
  const [lcViewMode, setLcViewMode] = useState<'detrended' | 'pre_detrend'>('detrended');
  const [showBeforeAfter, setShowBeforeAfter] = useState<boolean>(false);
  const [inspectorTab, setInspectorTab] = useState<'steps' | 'cadences' | 'features'>('steps');
  const [cadenceView, setCadenceView] = useState<'processed' | 'raw_excluded' | 'raw_all'>('processed');

  const [loading, setLoading] = useState(false);
  const [stageMessage, setStageMessage] = useState<string | null>(null);
  const [progressPercent, setProgressPercent] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRunAnalysis = async (e?: FormEvent) => {
    e?.preventDefault();
    const clean = targetId.trim();
    if (!clean) return;
    setLoading(true);
    setError(null);
    setProgressPercent(5);
    setStageMessage('Submitting asynchronous preprocessing, BLS & ML vetting job');

    try {
      const parsedPeriod =
        periodInput.trim() !== '' && Number.isFinite(Number(periodInput))
          ? Number(periodInput)
          : null;

      const payload = await submitDetectionAnalysis(
        {
          target_id: clean,
          mission,
          cadence,
          product_filename: initialProductFilename,
          flux_channel: fluxChannel,
          quality_mask_mode: qualityMask,
          normalization_mode: 'median',
          detrend_method: detrendMethod,
          detrend_window_cadences: windowCadences,
          sigma_upper: sigmaUpper,
          protect_coherent_dips: protectDips,
          period_days: parsedPeriod,
          run_bls_search: runBls,
          max_points: 2500,
          ml_model_name: mlModelName,
          ml_run_id: 'latest',
        },
        (update) => {
          setStageMessage(update.detail ?? update.stage.replaceAll('_', ' '));
          setProgressPercent(update.percent);
        },
      );

      onAnalysisComplete(payload);
      const ti = payload.preprocessing.transit_inspection;
      const mlConsensus = payload.ml_classification?.consensus;
      onLogActivity(
        'Photometric Signal Analysis',
        payload.target.canonical_name,
        ti
          ? `P=${ti.period_days.toFixed(4)} d · Depth=${ti.depth_ppm.toFixed(0)} ppm · SNR=${ti.snr.toFixed(1)}${mlConsensus ? ` · ML=${mlConsensus.primary_label}` : ''}`
          : '9-stage preprocessing complete',
        payload.download.cache_hit ? 'Local Cache' : 'NASA Archive',
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Signal analysis failed.');
    } finally {
      setLoading(false);
      setStageMessage(null);
      setProgressPercent(null);
    }
  };

  const prep = analysisResult?.preprocessing ?? null;
  const ti = prep?.transit_inspection ?? null;
  const mlClass = analysisResult?.ml_classification ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--exo-border)] pb-6">
        <div className="space-y-2 max-w-3xl">
          <ProvenanceStrip
            sourceType="Real NASA Observation"
            sourceDetail={
              prep
                ? `${prep.source_filename} · SHA-256 ${prep.raw_source_sha256.slice(0, 12)}…`
                : '9-stage reproducible Kepler/TESS photometric pipeline'
            }
            extra={prep ? `Config ${prep.config.config_hash}` : undefined}
          />
          <h1 className="font-display text-3xl font-bold tracking-tight text-[var(--exo-text)] [text-wrap:balance]">
            Photometric Signal Analysis
          </h1>
          <p className="text-sm text-[var(--exo-text-secondary)]">
            Execute quality filtering, stellar continuum detrending, Box Least Squares periodogram search,
            phase-folded transit inspection, and automated ML triage on real NASA MAST light curves.
          </p>
        </div>

        {analysisResult?.cnn_lightcurve_channels && (
          <button
            type="button"
            onClick={() =>
              onSendChannelsToCnn(
                analysisResult.target.canonical_name,
                analysisResult.cnn_lightcurve_channels!,
                mlClass?.extracted_features ?? null,
                mlModelName,
              )
            }
            className="flex items-center gap-2 border border-amber-600/50 bg-amber-500/10 px-4 py-2 text-xs font-semibold text-amber-800 dark:border-amber-400/60 dark:text-amber-200 transition-colors hover:bg-amber-500/20 whitespace-nowrap shrink-0"
          >
            <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Inspect in Model Evaluation</span>
          </button>
        )}
      </div>

      {error && (
        <ErrorBanner
          message={error}
          onRetry={() => void handleRunAnalysis()}
          onDismiss={() => setError(null)}
        />
      )}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12 items-start">
        <form
          onSubmit={handleRunAnalysis}
          className="observatory-panel xl:col-span-4 2xl:col-span-3 p-5 space-y-4"
        >
          <div className="flex items-center gap-2 border-b border-[var(--exo-border)] pb-3 text-sm font-semibold text-[var(--exo-text)]">
            <SlidersHorizontal className="h-4 w-4 text-[var(--exo-accent)]" aria-hidden="true" />
            <span>Pipeline Calibration</span>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="analysis-target" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
              Target Identifier
            </label>
            <input
              id="analysis-target"
              type="text"
              value={targetId}
              onChange={(e) => setTargetId(e.target.value)}
              className="exo-input w-full px-3 py-2 font-mono-tabular text-xs"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label htmlFor="mission-select" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
                Mission
              </label>
              <select
                id="mission-select"
                value={mission}
                onChange={(e) => setMission(e.target.value as 'Kepler' | 'K2' | 'TESS')}
                className="exo-input w-full px-2.5 py-2 text-xs"
              >
                <option value="Kepler">Kepler</option>
                <option value="K2">K2</option>
                <option value="TESS">TESS</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cadence-select" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
                Cadence
              </label>
              <select
                id="cadence-select"
                value={cadence}
                onChange={(e) => setCadence(e.target.value as 'long' | 'short' | 'any')}
                className="exo-input w-full px-2.5 py-2 text-xs"
              >
                <option value="long">Long</option>
                <option value="short">Short</option>
                <option value="any">Any</option>
              </select>
            </div>
          </div>

          {mission === 'TESS' && (
            <div className="flex items-start gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-2.5 text-[11px] leading-relaxed text-[var(--exo-text-secondary)]">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--exo-accent)]" aria-hidden="true" />
              <span>
                Single TESS sectors span ~27.4 d, capping blind BLS search at ~13.4 d. Supply a known period override if inspecting longer-period TOIs such as TOI-700 c (16.051 d).
              </span>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label htmlFor="flux-channel" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
                Flux Channel
              </label>
              <select
                id="flux-channel"
                value={fluxChannel}
                onChange={(e) => setFluxChannel(e.target.value as 'pdcsap' | 'sap')}
                className="exo-input w-full px-2.5 py-2 text-xs"
              >
                <option value="pdcsap">PDCSAP_FLUX</option>
                <option value="sap">SAP_FLUX</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="quality-mask" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
                Quality Mask
              </label>
              <select
                id="quality-mask"
                value={qualityMask}
                onChange={(e) =>
                  setQualityMask(e.target.value as 'default' | 'hard' | 'hardest' | 'none')
                }
                className="exo-input w-full px-2.5 py-2 text-xs"
              >
                <option value="default">Default</option>
                <option value="hard">Hard</option>
                <option value="hardest">Hardest</option>
                <option value="none">None</option>
              </select>
            </div>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="detrend-method" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
              Detrending Filter
            </label>
            <select
              id="detrend-method"
              value={detrendMethod}
              onChange={(e) =>
                setDetrendMethod(e.target.value as 'savgol' | 'running_median' | 'none')
              }
              className="exo-input w-full px-2.5 py-2 text-xs"
            >
              <option value="savgol">Iterative Savitzky-Golay</option>
              <option value="running_median">Running Median</option>
              <option value="none">No Detrending</option>
            </select>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="window-cadences" className="font-medium text-[var(--exo-text-secondary)]">
                Detrend Window (cadences)
              </label>
              <span className="font-mono-tabular text-[var(--exo-accent)]">{windowCadences}</span>
            </div>
            <input
              id="window-cadences"
              type="range"
              min={21}
              max={241}
              step={10}
              value={windowCadences}
              onChange={(e) => setWindowCadences(Number(e.target.value))}
              className="w-full accent-black dark:accent-white"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="sigma-upper" className="font-medium text-[var(--exo-text-secondary)]">
                Upper Flare Clip (sigma)
              </label>
              <span className="font-mono-tabular text-[var(--exo-accent)]">{sigmaUpper.toFixed(1)}σ</span>
            </div>
            <input
              id="sigma-upper"
              type="range"
              min={2.5}
              max={8.0}
              step={0.5}
              value={sigmaUpper}
              onChange={(e) => setSigmaUpper(Number(e.target.value))}
              className="w-full accent-black dark:accent-white"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="period-override" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
              Period Override (days, optional)
            </label>
            <input
              id="period-override"
              type="text"
              value={periodInput}
              onChange={(e) => setPeriodInput(e.target.value)}
              placeholder="Leave blank for blind BLS"
              className="exo-input w-full px-3 py-2 font-mono-tabular text-xs"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="ml-classifier-select" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
              Tabular ML Classifier (+ 1D-CNN)
            </label>
            <select
              id="ml-classifier-select"
              value={mlModelName}
              onChange={(e) =>
                setMlModelName(
                  e.target.value as 'random_forest' | 'xgboost' | 'logistic_regression',
                )
              }
              className="exo-input w-full px-2.5 py-2 text-xs"
            >
              <option value="random_forest">Random Forest (with tree CI)</option>
              <option value="xgboost">XGBoost</option>
              <option value="logistic_regression">Logistic Regression</option>
            </select>
          </div>

          <div className="space-y-2 pt-1 text-xs text-[var(--exo-text-secondary)]">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={protectDips}
                onChange={(e) => setProtectDips(e.target.checked)}
                className="accent-black dark:accent-white"
              />
              <span>Protect coherent downward transit dips</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={runBls}
                onChange={(e) => setRunBls(e.target.checked)}
                className="accent-black dark:accent-white"
              />
              <span>Compute BLS periodogram spectrum</span>
            </label>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 bg-[var(--exo-accent)] px-4 py-2.5 text-xs font-semibold text-[var(--exo-accent-fg)] transition-colors hover:bg-[var(--exo-accent-hover)] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{loading ? 'Processing FITS…' : 'Run Detection Analysis'}</span>
          </button>
        </form>

        <div className="xl:col-span-8 2xl:col-span-9 space-y-6">
          {loading && (
            <LoadingState
              title={`Running photometric preprocessing, BLS & ML classification on ${targetId}`}
              detail={stageMessage ?? 'Downloading cached or live MAST observation and folding light curve.'}
              progressPercent={progressPercent}
            />
          )}

          {!loading && !prep && (
            <EmptyState
              title="Ready for photometric signal analysis"
              description="Configure your detrending window and click Run Detection Analysis to inspect the interactive light curve, BLS periodogram, phase-folded transit profile, and automated ML triage with uncertainty."
              action={
                <button
                  type="button"
                  onClick={() => void handleRunAnalysis()}
                  className="bg-[var(--exo-accent)] px-4 py-2 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)]"
                >
                  Run Analysis on {targetId}
                </button>
              }
            />
          )}

          {!loading && prep && (
            <>
              <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
                <MetricTile
                  label="Detected Period"
                  value={ti ? ti.period_days.toFixed(5) : '—'}
                  unit="days"
                  delta={ti?.method}
                  tone="cyan"
                />
                <MetricTile
                  label="Transit Depth"
                  value={ti ? ti.depth_ppm.toFixed(1) : '—'}
                  unit="ppm"
                  delta={ti ? `${ti.depth_percent.toFixed(4)}%` : undefined}
                  tone="amber"
                />
                <MetricTile
                  label="Transit SNR"
                  value={ti ? ti.snr.toFixed(1) : '—'}
                  unit="σ"
                  delta={ti?.signal_detected ? '● Signal detected' : '▲ Below SNR 5.0'}
                  tone={ti?.signal_detected ? 'emerald' : 'neutral'}
                />
                <MetricTile
                  label="Noise (6.5hr CDPP)"
                  value={prep.noise_metrics.processed_cdpp_6_5hr_ppm.toFixed(1)}
                  unit="ppm"
                  delta={`${prep.noise_metrics.noise_improvement_factor.toFixed(2)}× vs raw`}
                  tone="cyan"
                />
              </div>

              {mlClass && (
                <section aria-label="ML Transit Classification" className="observatory-panel p-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--exo-border)] pb-3">
                    <div className="flex items-center gap-2">
                      <Cpu className="h-4 w-4 text-amber-700 dark:text-amber-400" aria-hidden="true" />
                      <h2 className="font-display text-base font-semibold text-[var(--exo-text)]">
                        ML Transit Triage &amp; Uncertainty Breakdown
                      </h2>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      {mlClass.cnn_preprocessing_parity && (
                        <span className="border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] px-2.5 py-1 font-mono-tabular text-[11px] text-[var(--exo-text-secondary)]">
                          CNN Parity: {mlClass.cnn_preprocessing_parity}
                        </span>
                      )}
                      {mlClass.consensus && (
                        <span
                          className={`inline-flex items-center gap-1.5 border px-2.5 py-1 text-[11px] font-medium ${
                            mlClass.consensus.models_agree
                              ? 'border-emerald-600/40 bg-emerald-50 text-emerald-800 dark:border-emerald-500/50 dark:bg-emerald-950/30 dark:text-emerald-300'
                              : 'border-amber-600/40 bg-amber-50 text-amber-800 dark:border-amber-500/50 dark:bg-amber-950/30 dark:text-amber-300'
                          }`}
                        >
                          {mlClass.consensus.models_agree ? (
                            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : (
                            <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                          <span>
                            {mlClass.consensus.models_agree ? 'Models Agree' : 'Models Diverge'} · Mean{' '}
                            {mlClass.consensus.combined_mean_score.toFixed(3)}
                          </span>
                        </span>
                      )}
                    </div>
                  </div>

                  {mlClass.error && (
                    <div className="border border-amber-600/40 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-500/40 dark:bg-amber-950/20 dark:text-amber-200">
                      ML Vetting Notice ({mlClass.status}): {mlClass.error}
                    </div>
                  )}

                  {(mlClass.tabular_prediction || mlClass.cnn_prediction) && (
                    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                      {mlClass.tabular_prediction && (
                        <PredictionSummaryCard
                          title="Extracted Physical Feature Classifier"
                          prediction={mlClass.tabular_prediction}
                        />
                      )}
                      {mlClass.cnn_prediction && (
                        <PredictionSummaryCard
                          title="Phase-Folded Light-Curve 1D-CNN"
                          prediction={mlClass.cnn_prediction}
                        />
                      )}
                    </div>
                  )}
                </section>
              )}

              <PlotlyLightCurveWithMarkers
                preprocessing={prep}
                showMarkers={showMarkers}
                viewMode={lcViewMode}
                controls={
                  <>
                    <div className="flex border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-0.5 text-xs">
                      <button
                        type="button"
                        onClick={() => setLcViewMode('detrended')}
                        className={`px-2.5 py-1 whitespace-nowrap ${
                          lcViewMode === 'detrended'
                            ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                            : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
                        }`}
                      >
                        Detrended
                      </button>
                      <button
                        type="button"
                        onClick={() => setLcViewMode('pre_detrend')}
                        className={`px-2.5 py-1 whitespace-nowrap ${
                          lcViewMode === 'pre_detrend'
                            ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                            : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
                        }`}
                      >
                        Pre-Detrend + Trend
                      </button>
                    </div>

                    <button
                      type="button"
                      onClick={() => setShowMarkers((v) => !v)}
                      className={`border px-2.5 py-1 text-xs whitespace-nowrap ${
                        showMarkers
                          ? 'border-amber-600/50 text-amber-800 bg-amber-50 dark:border-amber-500/50 dark:text-amber-300 dark:bg-amber-500/10'
                          : 'border-[var(--exo-border)] text-[var(--exo-text-secondary)]'
                      }`}
                    >
                      {showMarkers ? 'Hide Markers' : 'Show Markers'}
                    </button>

                    <button
                      type="button"
                      onClick={() => setShowBeforeAfter((v) => !v)}
                      className="border border-[var(--exo-border)] px-2.5 py-1 text-xs text-[var(--exo-text-secondary)] hover:border-[var(--exo-accent)] hover:text-[var(--exo-text)] whitespace-nowrap"
                    >
                      {showBeforeAfter ? 'Hide 3-Panel Audit' : '3-Panel Audit'}
                    </button>
                  </>
                }
              />

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <PlotlyPeriodogram
                  periodogram={ti?.bls_periodogram}
                  activePeriodDays={ti?.period_days}
                />
                <PlotlyPhaseFold phaseFolded={prep.phase_folded} inspection={ti} />
              </div>

              {ti && ti.assessment_notes.length > 0 && (
                <div className="observatory-panel p-4 space-y-2">
                  <div className="text-xs font-semibold text-[var(--exo-text)]">
                    Transit &amp; Eclipsing-Binary Diagnostics
                  </div>
                  <ul className="space-y-1 text-xs text-[var(--exo-text-secondary)]">
                    {ti.assessment_notes.map((note, idx) => (
                      <li key={idx}>• {note}</li>
                    ))}
                  </ul>
                </div>
              )}

              {showBeforeAfter && (
                <div className="space-y-3">
                  <h2 className="font-display text-base font-semibold text-[var(--exo-text)]">
                    Before-and-After Preprocessing Comparison
                  </h2>
                  <PlotlyBeforeAfter result={prep} />
                </div>
              )}

              <section aria-label="Signal and Measurement Inspector" className="observatory-panel p-5 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--exo-border)] pb-3">
                  <div className="flex items-center gap-2">
                    <Database className="h-4 w-4 text-[var(--exo-accent)]" aria-hidden="true" />
                    <h2 className="font-display text-base font-semibold text-[var(--exo-text)]">
                      Signal &amp; Measurement Inspector
                    </h2>
                  </div>

                  <div className="flex border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-0.5 text-xs">
                    <button
                      type="button"
                      onClick={() => setInspectorTab('steps')}
                      className={`px-3 py-1 whitespace-nowrap ${
                        inspectorTab === 'steps'
                          ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                          : 'text-[var(--exo-text-secondary)]'
                      }`}
                    >
                      9-Stage Audit ({prep.step_logs.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setInspectorTab('cadences')}
                      className={`px-3 py-1 whitespace-nowrap ${
                        inspectorTab === 'cadences'
                          ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                          : 'text-[var(--exo-text-secondary)]'
                      }`}
                    >
                      Cadence Measurements
                    </button>
                    <button
                      type="button"
                      onClick={() => setInspectorTab('features')}
                      className={`px-3 py-1 whitespace-nowrap ${
                        inspectorTab === 'features'
                          ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                          : 'text-[var(--exo-text-secondary)]'
                      }`}
                    >
                      Extracted ML Features
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6 text-xs">
                  <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--exo-text-muted)]">Duration / Epoch</div>
                    <div className="font-mono-tabular mt-1 text-[var(--exo-text)]">
                      {ti ? `${ti.duration_hours.toFixed(2)}h · ${ti.epoch_bjd.toFixed(3)}` : '—'}
                    </div>
                  </div>
                  <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--exo-text-muted)]">Odd / Even Depth</div>
                    <div className="font-mono-tabular mt-1 text-[var(--exo-text)]">
                      {ti?.odd_depth_ppm != null && ti?.even_depth_ppm != null
                        ? `${ti.odd_depth_ppm.toFixed(0)} / ${ti.even_depth_ppm.toFixed(0)} ppm`
                        : '—'}
                    </div>
                  </div>
                  <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--exo-text-muted)]">Odd-Even / Sec.</div>
                    <div className="font-mono-tabular mt-1 text-[var(--exo-text)]">
                      {ti?.odd_even_diff_sigma != null ? `${ti.odd_even_diff_sigma.toFixed(2)}σ` : '—'} ·{' '}
                      {ti?.secondary_depth_ppm != null ? `${ti.secondary_depth_ppm.toFixed(0)} ppm` : '—'}
                    </div>
                  </div>
                  <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--exo-text-muted)]">In / Out Cadences</div>
                    <div className="font-mono-tabular mt-1 text-[var(--exo-text)]">
                      {ti ? `${ti.in_transit_cadences} / ${ti.out_of_transit_cadences}` : '—'}
                    </div>
                  </div>
                  <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--exo-text-muted)]">Retention / Quality</div>
                    <div className="font-mono-tabular mt-1 text-[var(--exo-text)]">
                      {prep.noise_metrics.retention_percent.toFixed(1)}% ({prep.quality_report.quality_flagged_count} flagged)
                    </div>
                  </div>
                  <div className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--exo-text-muted)]">Outliers / Dips Saved</div>
                    <div className="font-mono-tabular mt-1 text-[var(--exo-text)]">
                      {prep.outlier_report.upper_outliers_flagged + prep.outlier_report.lower_outliers_flagged} clip ·{' '}
                      {prep.outlier_report.coherent_dips_protected} dips
                    </div>
                  </div>
                </div>

                {inspectorTab === 'steps' && (
                  <div className="overflow-x-auto border border-[var(--exo-border)]">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                        <tr>
                          <th scope="col" className="px-3 py-2 font-medium">#</th>
                          <th scope="col" className="px-3 py-2 font-medium">Operation</th>
                          <th scope="col" className="px-3 py-2 font-medium text-right">In → Out</th>
                          <th scope="col" className="px-3 py-2 font-medium text-right">Flagged</th>
                          <th scope="col" className="px-3 py-2 font-medium">Notes</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                        {prep.step_logs.map((step) => (
                          <tr key={step.step_index} className="hover:bg-[var(--exo-surface-subtle)]">
                            <td className="font-mono-tabular px-3 py-2 text-[var(--exo-text-muted)]">
                              {step.step_index}
                            </td>
                            <td className="font-mono-tabular px-3 py-2 text-[var(--exo-text)]">
                              {step.operation}
                            </td>
                            <td className="font-mono-tabular px-3 py-2 text-right text-[var(--exo-text-secondary)]">
                              {step.input_count} → {step.output_count}
                            </td>
                            <td className="font-mono-tabular px-3 py-2 text-right text-amber-700 dark:text-amber-300">
                              {step.flagged_or_excluded}
                            </td>
                            <td className="px-3 py-2 text-[var(--exo-text-secondary)]">{step.notes}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {inspectorTab === 'cadences' && (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                      <div className="flex border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-0.5">
                        <button
                          type="button"
                          onClick={() => setCadenceView('processed')}
                          className={`px-3 py-1 ${
                            cadenceView === 'processed'
                              ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                              : 'text-[var(--exo-text-secondary)]'
                          }`}
                        >
                          Processed Cadences ({prep.processed_time.length})
                        </button>
                        <button
                          type="button"
                          onClick={() => setCadenceView('raw_excluded')}
                          className={`px-3 py-1 ${
                            cadenceView === 'raw_excluded'
                              ? 'bg-[var(--exo-surface)] text-amber-700 dark:text-amber-300 font-medium'
                              : 'text-[var(--exo-text-secondary)]'
                          }`}
                        >
                          Excluded Raw Cadences
                        </button>
                        <button
                          type="button"
                          onClick={() => setCadenceView('raw_all')}
                          className={`px-3 py-1 ${
                            cadenceView === 'raw_all'
                              ? 'bg-[var(--exo-surface)] text-[var(--exo-accent)] font-medium'
                              : 'text-[var(--exo-text-secondary)]'
                          }`}
                        >
                          Raw Cadence Stream ({prep.raw_time.length})
                        </button>
                      </div>
                      <span className="text-[var(--exo-text-muted)]">Showing first 60 matching cadences</span>
                    </div>

                    <div className="overflow-x-auto border border-[var(--exo-border)] max-h-80 overflow-y-auto">
                      {cadenceView === 'processed' ? (
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                            <tr>
                              <th scope="col" className="px-3 py-2 font-medium">Idx</th>
                              <th scope="col" className="px-3 py-2 font-medium text-right">Time</th>
                              <th scope="col" className="px-3 py-2 font-medium text-right">Pre-Detrend</th>
                              <th scope="col" className="px-3 py-2 font-medium text-right">Trend Model</th>
                              <th scope="col" className="px-3 py-2 font-medium text-right">Detrended Flux</th>
                              <th scope="col" className="px-3 py-2 font-medium text-right">Flux Err</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                            {prep.processed_time.slice(0, 60).map((t, i) => (
                              <tr key={i} className="hover:bg-[var(--exo-surface-subtle)]">
                                <td className="font-mono-tabular px-3 py-1.5 text-[var(--exo-text-muted)]">
                                  {i}
                                </td>
                                <td className="font-mono-tabular px-3 py-1.5 text-right text-[var(--exo-text)]">
                                  {t.toFixed(5)}
                                </td>
                                <td className="font-mono-tabular px-3 py-1.5 text-right text-[var(--exo-text-secondary)]">
                                  {prep.pre_detrend_flux[i]?.toFixed(6) ?? '—'}
                                </td>
                                <td className="font-mono-tabular px-3 py-1.5 text-right text-[var(--exo-text-muted)]">
                                  {prep.trend_model[i]?.toFixed(6) ?? '—'}
                                </td>
                                <td className="font-mono-tabular px-3 py-1.5 text-right text-[var(--exo-accent)]">
                                  {prep.processed_flux[i]?.toFixed(6) ?? '—'}
                                </td>
                                <td className="font-mono-tabular px-3 py-1.5 text-right text-[var(--exo-text-muted)]">
                                  {prep.processed_flux_err[i] != null
                                    ? Number(prep.processed_flux_err[i]).toExponential(2)
                                    : '—'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      ) : (
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                            <tr>
                              <th scope="col" className="px-3 py-2 font-medium">Raw Idx</th>
                              <th scope="col" className="px-3 py-2 font-medium text-right">Time</th>
                              <th scope="col" className="px-3 py-2 font-medium text-right">Normalized Raw Flux</th>
                              <th scope="col" className="px-3 py-2 font-medium">Pipeline Status</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                            {prep.raw_time
                              .map((t, i) => ({
                                idx: i,
                                time: t,
                                flux: prep.raw_normalized_flux[i],
                                status: prep.raw_status[i] ?? 'retained',
                              }))
                              .filter((row) =>
                                cadenceView === 'raw_excluded' ? row.status !== 'retained' : true,
                              )
                              .slice(0, 60)
                              .map((row) => (
                                <tr key={row.idx} className="hover:bg-[var(--exo-surface-subtle)]">
                                  <td className="font-mono-tabular px-3 py-1.5 text-[var(--exo-text-muted)]">
                                    {row.idx}
                                  </td>
                                  <td className="font-mono-tabular px-3 py-1.5 text-right text-[var(--exo-text)]">
                                    {Number.isFinite(row.time) ? row.time.toFixed(5) : 'NaN'}
                                  </td>
                                  <td className="font-mono-tabular px-3 py-1.5 text-right text-[var(--exo-text-secondary)]">
                                    {row.flux != null && Number.isFinite(row.flux)
                                      ? row.flux.toFixed(6)
                                      : 'NaN'}
                                  </td>
                                  <td
                                    className={`font-mono-tabular px-3 py-1.5 ${
                                      row.status === 'retained'
                                        ? 'text-emerald-700 dark:text-emerald-300'
                                        : 'text-amber-700 dark:text-amber-300'
                                    }`}
                                  >
                                    {row.status}
                                  </td>
                                </tr>
                              ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  </div>
                )}

                {inspectorTab === 'features' && (
                  <div>
                    {mlClass?.extracted_features ? (
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6 text-xs">
                        {Object.entries(mlClass.extracted_features).map(([k, v]) => (
                          <div
                            key={k}
                            className="border border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] px-3 py-2"
                          >
                            <div className="text-[11px] text-[var(--exo-text-muted)] truncate">{k}</div>
                            <div className="font-mono-tabular mt-0.5 text-[var(--exo-text)]">
                              {v !== null && v !== undefined ? Number(v).toPrecision(5) : 'imputed at inference'}
                            </div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="text-xs text-[var(--exo-text-secondary)]">
                        No extracted ML feature vector recorded for this run.
                      </div>
                    )}
                  </div>
                )}
              </section>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
