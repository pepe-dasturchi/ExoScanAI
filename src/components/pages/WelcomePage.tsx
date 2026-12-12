import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  Compass,
  Cpu,
  Database,
  Play,
  SlidersHorizontal,
} from 'lucide-react';
import { useTheme } from '../../lib/theme';
import type { HealthStatus, MlEvaluationReport, ProvenanceRecord } from '../../types/exoscan';
import ChartCard from '../ui/ChartCard';
import { MetricTile, ProvenanceStrip } from '../ui/DataStates';

interface WelcomePageProps {
  health: HealthStatus | null;
  mlReport: MlEvaluationReport | null;
  cachedObservations: ProvenanceRecord[];
  onNavigate: (page: 'overview' | 'targets' | 'analysis' | 'evaluation' | 'docs') => void;
  onInspectTarget: (targetId: string, page?: 'targets' | 'analysis') => void;
  onStartTour: () => void;
}

const PIPELINE_STEPS = [
  {
    num: '01',
    title: 'NASA Archive Resolution & FITS Download',
    summary:
      'Queries the NASA Exoplanet Archive TAP catalog and STScI MAST CAOM registry to fetch genuine Kepler/TESS light-curve FITS telemetry with SHA-256 checksums.',
    detail: 'Outputs: PDCSAP/SAP flux columns, quality flags, stellar radius, mass & Teff.',
    targetPage: 'targets' as const,
  },
  {
    num: '02',
    title: 'Spacecraft Quality Masking & Flare Clipping',
    summary:
      'Strips telemetry points corrupted by reaction-wheel zero crossings, coarse pointing, and upward stellar flares while guarding coherent downward transit dips.',
    detail: 'Outputs: Retained clean cadence stream & excluded-point provenance audit.',
    targetPage: 'analysis' as const,
  },
  {
    num: '03',
    title: 'Transit-Protected Continuum Detrending',
    summary:
      'Removes slow starspot rotation curves and thermal drift using iterative gap-aware Savitzky-Golay or median filters without flattening transit depth.',
    detail: 'Outputs: Flattened relative flux & 6.5-hour CDPP noise improvement ratio.',
    targetPage: 'analysis' as const,
  },
  {
    num: '04',
    title: 'Box Least Squares (BLS) Periodogram Search',
    summary:
      'Tests hundreds of candidate orbital periods to surface repeating box-shaped starlight dips, clearly exposing harmonics and single-sector baseline limits.',
    detail: 'Outputs: Power spectrum across trial periods, peak period P, and epoch T0.',
    targetPage: 'analysis' as const,
  },
  {
    num: '05',
    title: 'Phase Folding & Binary Star Vetting',
    summary:
      'Stacks all periodic orbits onto phase [-0.5, +0.5] and measures odd-even depth parity and secondary eclipses to catch grazing eclipsing binary impostors.',
    detail: 'Outputs: Binned transit curve, SNR, odd_even_diff_sigma & secondary depth.',
    targetPage: 'analysis' as const,
  },
  {
    num: '06',
    title: 'Dual-Track ML Vetting & Calibration Audit',
    summary:
      'Evaluates blind photometric observables via trained ensemble trees alongside a 3-channel 1D-CNN, pairing ranking scores with uncertainty tiers & Platt calibration.',
    detail: 'Outputs: Ranking score, tree agreement CI, and cohort-boundary warnings.',
    targetPage: 'evaluation' as const,
  },
];

export default function WelcomePage({
  health,
  mlReport,
  cachedObservations,
  onNavigate,
  onInspectTarget,
  onStartTour,
}: WelcomePageProps) {
  const [activePipelineIdx, setActivePipelineIdx] = useState(0);
  const [selectedSampleIdx, setSelectedSampleIdx] = useState(0);
  const previewChartRef = useRef<HTMLDivElement | null>(null);
  const { plotlyTheme } = useTheme();

  const sampleViews = mlReport?.lightcurve_cnn_track?.sample_views ?? [];
  const activeSample = sampleViews[selectedSampleIdx] ?? sampleViews[0] ?? null;

  useEffect(() => {
    let active = true;
    const node = previewChartRef.current;
    if (!node || !activeSample) return;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active || !previewChartRef.current) return;
      const Plotly =
        (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ??
        PlotlyModule;
      const bins = activeSample.local_view.map((_, idx) => idx);

      void Plotly.react(
        previewChartRef.current,
        [
          {
            x: bins,
            y: activeSample.global_view,
            type: 'scatter',
            mode: 'lines',
            name: 'Global Orbit [-0.5, +0.5]',
            line: { color: plotlyTheme.slate, width: 1.8 },
          },
          {
            x: bins,
            y: activeSample.local_view,
            type: 'scatter',
            mode: 'lines',
            name: 'Local Transit Zoom',
            line: { color: plotlyTheme.cyan, width: 2.5 },
          },
          {
            x: bins,
            y: activeSample.odd_even_diff,
            type: 'scatter',
            mode: 'lines',
            name: 'Odd − Even Difference',
            line: { color: plotlyTheme.amber, width: 1.5, dash: 'dot' },
          },
        ],
        {
          paper_bgcolor: plotlyTheme.paperBg,
          plot_bgcolor: plotlyTheme.plotBg,
          font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
          margin: { t: 28, r: 18, b: 44, l: 62 },
          legend: { orientation: 'h', y: 1.15, x: 0, font: { size: 10 } },
          xaxis: {
            title: { text: 'Phase Bin (0–63 centered on transit midpoint)', standoff: 8 },
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          yaxis: {
            title: { text: 'Scaled Relative Depth', standoff: 8 },
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          hovermode: 'x unified',
        },
        { responsive: true, displaylogo: false },
      );
    });

    const ro = new ResizeObserver(() => {
      if (!previewChartRef.current) return;
      void import('plotly.js-dist-min').then((m) => {
        const P = (m as unknown as { default?: typeof import('plotly.js-dist-min') }).default ?? m;
        if (previewChartRef.current) P.Plots.resize(previewChartRef.current);
      });
    });
    ro.observe(node);

    return () => {
      active = false;
      ro.disconnect();
    };
  }, [activeSample, plotlyTheme]);

  const activeStep = PIPELINE_STEPS[activePipelineIdx];
  const cachedCount = health?.cached_observations_count ?? cachedObservations.length;
  const blsXgPr = mlReport?.bls_photometric_track?.models?.xgboost?.test_metrics?.pr_auc;
  const tessToiCount = mlReport?.cross_mission_tess_track?.cohort_stats?.total_clean_tois;

  return (
    <div className="mx-auto max-w-6xl space-y-14 py-2">
      {/* HERO SECTION */}
      <section className="observatory-panel p-7 sm:p-10 space-y-7">
        <div className="space-y-4 max-w-3xl">
          <ProvenanceStrip
            sourceType="Real NASA Observation"
            sourceDetail="NASA MAST CAOM + Exoplanet Archive TAP · Star-Grouped ML Benchmark"
            extra={health?.ml_artifacts_ready ? `${health.available_models.length} verified artifacts` : undefined}
          />
          <h1 className="font-display text-3xl sm:text-5xl font-bold tracking-tight text-[var(--exo-text)] [text-wrap:balance] leading-[1.1]">
            Discover &amp; Vet Exoplanet Transits on Real NASA Space-Telescope Telemetry
          </h1>
          <p className="text-base leading-relaxed text-[var(--exo-text-secondary)]">
            EXO-SCAN combines reproducible Kepler &amp; TESS light-curve detrending, Box Least Squares
            periodograms, and dual-track machine learning models—so astronomers, students, and ML
            engineers can inspect genuine stellar dips without black-box hype.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onNavigate('targets')}
            className="inline-flex items-center gap-2 bg-[var(--exo-accent)] px-5 py-2.5 text-sm font-semibold text-[var(--exo-accent-fg)] transition-colors hover:bg-[var(--exo-accent-hover)] whitespace-nowrap"
          >
            <span>Explore EXO-SCAN</span>
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </button>

          <a
            href="#how-it-works"
            onClick={(e) => {
              e.preventDefault();
              document.getElementById('how-it-works')?.scrollIntoView({ behavior: 'smooth' });
            }}
            className="inline-flex items-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] px-5 py-2.5 text-sm font-medium text-[var(--exo-text)] transition-colors hover:border-[var(--exo-accent)] whitespace-nowrap"
          >
            <span>How It Works</span>
          </a>

          <button
            type="button"
            onClick={onStartTour}
            className="inline-flex items-center gap-2 px-3 py-2.5 text-sm font-medium text-[var(--exo-accent)] hover:underline whitespace-nowrap"
          >
            <Compass className="h-4 w-4" aria-hidden="true" />
            <span>Launch 9-Step Guided Tour</span>
          </button>
        </div>

        <div className="grid grid-cols-2 gap-4 pt-2 sm:grid-cols-4">
          <MetricTile
            label="Cached NASA FITS"
            value={cachedCount > 0 ? cachedCount.toLocaleString() : 'Ready'}
            unit={cachedCount > 0 ? 'files' : undefined}
            delta="Live MAST & local registry"
            tone="cyan"
          />
          <MetricTile
            label="Kepler Training Cohort"
            value={
              mlReport
                ? (
                    mlReport.tabular_catalog_track.split_summary.train.total_kois +
                    mlReport.tabular_catalog_track.split_summary.val.total_kois +
                    mlReport.tabular_catalog_track.split_summary.test.total_kois
                  ).toLocaleString()
                : '7,328'
            }
            unit="KOIs"
            delta="Star-grouped zero overlap"
          />
          <MetricTile
            label="Blind BLS Hold-Out PR-AUC"
            value={blsXgPr !== undefined ? blsXgPr.toFixed(3) : '0.936'}
            delta="XGBoost (9 shared features)"
            tone="amber"
          />
          <MetricTile
            label="Cross-Mission TESS Cohort"
            value={tessToiCount ? tessToiCount.toLocaleString() : '2,712'}
            unit="TOIs"
            delta="Zero-shot out-of-distribution"
          />
        </div>
      </section>

      {/* INTERACTIVE HOW IT WORKS PIPELINE */}
      <section id="how-it-works" className="space-y-6 scroll-mt-20">
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--exo-border)] pb-4">
          <div className="space-y-1">
            <div className="font-mono-tabular text-xs uppercase tracking-wider text-[var(--exo-accent)]">
              End-to-End Scientific Workflow
            </div>
            <h2 className="font-display text-2xl font-bold text-[var(--exo-text)]">
              How EXO-SCAN Turns Raw Starlight into Vetted Candidates
            </h2>
          </div>
          <button
            type="button"
            onClick={() => onInspectTarget('Kepler-10', 'analysis')}
            className="inline-flex items-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3.5 py-2 text-xs font-medium text-[var(--exo-text)] hover:border-[var(--exo-accent)] whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5 text-[var(--exo-accent)]" aria-hidden="true" />
            <span>Run Live Analysis on Kepler-10</span>
          </button>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
          <div className="lg:col-span-5 space-y-2">
            {PIPELINE_STEPS.map((step, idx) => {
              const selected = activePipelineIdx === idx;
              return (
                <button
                  key={step.num}
                  type="button"
                  onClick={() => setActivePipelineIdx(idx)}
                  className={`flex w-full items-start gap-3 border p-3.5 text-left transition-colors ${
                    selected
                      ? 'border-[var(--exo-accent)] bg-[var(--exo-surface)]'
                      : 'border-[var(--exo-border-subtle)] bg-[var(--exo-surface-subtle)] hover:border-[var(--exo-border)]'
                  }`}
                >
                  <span
                    className={`font-mono-tabular text-xs font-semibold pt-0.5 ${
                      selected ? 'text-[var(--exo-accent)]' : 'text-[var(--exo-text-muted)]'
                    }`}
                  >
                    {step.num}
                  </span>
                  <span className="min-w-0">
                    <span className="block text-sm font-semibold text-[var(--exo-text)]">
                      {step.title}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>

          <div className="lg:col-span-7 observatory-panel p-6 space-y-5">
            <div className="flex items-center justify-between gap-2 border-b border-[var(--exo-border)] pb-3">
              <span className="font-mono-tabular text-xs font-semibold text-[var(--exo-accent)]">
                Stage {activeStep.num} Details
              </span>
              <button
                type="button"
                onClick={() => onNavigate(activeStep.targetPage)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--exo-accent)] hover:underline whitespace-nowrap"
              >
                <span>Open Stage Workspace</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
            <h3 className="font-display text-xl font-bold text-[var(--exo-text)]">
              {activeStep.title}
            </h3>
            <p className="text-sm leading-relaxed text-[var(--exo-text-secondary)]">
              {activeStep.summary}
            </p>
            <div className="observatory-panel-subtle px-4 py-3 font-mono-tabular text-xs text-[var(--exo-text)]">
              {activeStep.detail}
            </div>
          </div>
        </div>
      </section>

      {/* REAL NASA DATA INTERACTIVE PREVIEW */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1">
            <ProvenanceStrip
              sourceType="Real NASA Observation"
              sourceDetail="Held-out Kepler MAST FITS Light-Curve Samples (Never Seen During CNN Training)"
            />
            <h2 className="font-display text-2xl font-bold text-[var(--exo-text)]">
              Inspect Real Held-Out NASA Transit Profiles
            </h2>
          </div>
          {sampleViews.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {sampleViews.map((sv, idx) => (
                <button
                  key={sv.kepoi_name}
                  type="button"
                  onClick={() => setSelectedSampleIdx(idx)}
                  className={`border px-3 py-1.5 text-xs font-mono-tabular transition-colors whitespace-nowrap ${
                    selectedSampleIdx === idx
                      ? 'border-[var(--exo-accent)] bg-[var(--exo-surface)] font-semibold text-[var(--exo-accent)]'
                      : 'border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
                  }`}
                >
                  {sv.kepoi_name} ({sv.label === 1 ? 'Confirmed' : 'False Pos'})
                </button>
              ))}
            </div>
          )}
        </div>

        {activeSample ? (
          <ChartCard
            title={`Observed Kepler FITS Folded Profile — ${activeSample.kepoi_name} (KIC ${activeSample.kepid})`}
            subtitle={`Official Disposition: ${activeSample.label === 1 ? 'CONFIRMED Planet' : 'FALSE POSITIVE'} · Source: ${activeSample.source_fits}`}
            badgeText="Real Held-Out Test FITS"
            controls={
              <button
                type="button"
                onClick={() => onInspectTarget(`KIC ${activeSample.kepid}`, 'analysis')}
                className="inline-flex items-center gap-1.5 bg-[var(--exo-accent)] px-3 py-1 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)] whitespace-nowrap"
              >
                <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Analyze KIC {activeSample.kepid} Live</span>
              </button>
            }
            guide={{
              plainEnglish:
                'Compare a real confirmed planet dip (smooth symmetric U-shaped drop, flat odd-even curve) against astrophysical false positives (asymmetric or noisy odd-even differences).',
              howToRead:
                'Teal shows the zoomed center around transit midpoint; grey shows the full orbit baseline; dotted amber subtracts odd from even transits.',
            }}
            footer={
              <>
                <span className="font-mono-tabular">
                  {activeSample.kepoi_name} · {activeSample.source_fits}
                </span>
                <span>Zero synthetic curves — loaded from active evaluation artifact</span>
              </>
            }
          >
            <div ref={previewChartRef} className="h-[310px] w-full cursor-crosshair" />
          </ChartCard>
        ) : (
          <div className="observatory-panel p-6 flex flex-wrap items-center justify-between gap-4">
            <div className="text-sm text-[var(--exo-text-secondary)]">
              Open Signal Analysis to download and fold a live Kepler or TESS FITS light curve directly from NASA MAST.
            </div>
            <button
              type="button"
              onClick={() => onInspectTarget('Kepler-10', 'analysis')}
              className="bg-[var(--exo-accent)] px-4 py-2 text-xs font-semibold text-[var(--exo-accent-fg)] whitespace-nowrap"
            >
              Launch Live Kepler-10 Run
            </button>
          </div>
        )}
      </section>

      {/* CORE CAPABILITIES GRID */}
      <section className="space-y-4">
        <h2 className="font-display text-2xl font-bold text-[var(--exo-text)]">
          Observatory Workspace Modules
        </h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          <button
            type="button"
            onClick={() => onNavigate('targets')}
            className="observatory-panel p-5 text-left space-y-2.5 transition-colors hover:border-[var(--exo-accent)]"
          >
            <Compass className="h-5 w-5 text-[var(--exo-accent)]" aria-hidden="true" />
            <div className="font-display text-base font-semibold text-[var(--exo-text)]">
              Target &amp; KOI Search
            </div>
            <p className="text-xs leading-relaxed text-[var(--exo-text-secondary)]">
              Resolve Kepler stars, KIC/TIC IDs, and filter NASA’s Cumulative KOI archive with plain-language dispositions.
            </p>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('analysis')}
            className="observatory-panel p-5 text-left space-y-2.5 transition-colors hover:border-[var(--exo-accent)]"
          >
            <SlidersHorizontal className="h-5 w-5 text-[var(--exo-accent)]" aria-hidden="true" />
            <div className="font-display text-base font-semibold text-[var(--exo-text)]">
              Signal Analysis
            </div>
            <p className="text-xs leading-relaxed text-[var(--exo-text-secondary)]">
              Tune detrending windows, run blind BLS searches, inspect phase folds, and audit every removed cadence.
            </p>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('evaluation')}
            className="observatory-panel p-5 text-left space-y-2.5 transition-colors hover:border-[var(--exo-accent)]"
          >
            <Cpu className="h-5 w-5 text-amber-700 dark:text-amber-300" aria-hidden="true" />
            <div className="font-display text-base font-semibold text-[var(--exo-text)]">
              Model Evaluation &amp; Triage
            </div>
            <p className="text-xs leading-relaxed text-[var(--exo-text-secondary)]">
              Run saved ML weights, inspect tree confidence intervals, Platt calibration, and zero-shot TESS transfer.
            </p>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('docs')}
            className="observatory-panel p-5 text-left space-y-2.5 transition-colors hover:border-[var(--exo-accent)]"
          >
            <BookOpen className="h-5 w-5 text-emerald-700 dark:text-emerald-300" aria-hidden="true" />
            <div className="font-display text-base font-semibold text-[var(--exo-text)]">
              Methodology &amp; Limits
            </div>
            <p className="text-xs leading-relaxed text-[var(--exo-text-secondary)]">
              Review dataset labeling policy, prevalence boundaries, multi-sector BLS behavior, and NASA attribution DOIs.
            </p>
          </button>
        </div>
      </section>

      {/* SCIENTIFIC BOUNDARIES & HONEST LIMITATIONS */}
      <section className="observatory-panel p-6 space-y-4">
        <div className="flex items-center gap-2.5">
          <AlertTriangle className="h-4 w-4 text-amber-700 dark:text-amber-300 shrink-0" aria-hidden="true" />
          <h2 className="font-display text-lg font-bold text-[var(--exo-text)]">
            Scientific Integrity &amp; Known Analytical Boundaries
          </h2>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3 text-xs leading-relaxed text-[var(--exo-text-secondary)]">
          <div className="observatory-panel-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--exo-text)]">
              Ranking Scores ≠ Discovery Confirmation
            </div>
            <p>
              Trained models separate confirmed KOIs (~37.5% positive cohort) from vetted false positives. In blind surveys where planets appear in &lt;5% of stars, high ranking scores remain triage signals requiring radial-velocity or high-resolution follow-up.
            </p>
          </div>

          <div className="observatory-panel-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--exo-text)]">
              Single-Sector Period Ceiling (TOI-700 Proof)
            </div>
            <p>
              Individual 27.4-day TESS sectors cap single-sector blind BLS at ~13.4 days (48% of span), missing longer periods such as TOI-700 c (16.051 d) unless multiple sectors are stitched together.
            </p>
          </div>

          <div className="observatory-panel-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--exo-text)]">
              Cross-Mission Kepler → TESS Domain Shift
            </div>
            <p>
              Across 2,712 non-Kepler TESS TOIs, zero-shot PR-AUC falls from ~0.936 (Kepler) to ~0.718 (TESS) due to 21&quot; camera pixels, blending, and shorter observation windows.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[var(--exo-border)] pt-4 text-xs text-[var(--exo-text-secondary)]">
          <div className="flex items-center gap-2">
            <Database className="h-3.5 w-3.5 text-[var(--exo-accent)]" aria-hidden="true" />
            <span>Astropy BLS · SciPy · scikit-learn · XGBoost · PyTorch 1D-CNN · FastAPI · React + Plotly WebGL</span>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('docs')}
            className="font-medium text-[var(--exo-accent)] hover:underline whitespace-nowrap"
          >
            Read Full Methodology &amp; Citations
          </button>
        </div>
      </section>
    </div>
  );
}
