import { BookOpen, CheckCircle2, Compass, ShieldAlert } from 'lucide-react';
import type { MlEvaluationReport } from '../../types/exoscan';
import { ProvenanceStrip } from '../ui/DataStates';

interface MethodologyDocsPageProps {
  report: MlEvaluationReport | null;
  onStartTour: () => void;
}

export default function MethodologyDocsPage({
  report,
  onStartTour,
}: MethodologyDocsPageProps) {
  return (
    <div className="space-y-8 max-w-5xl">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--exo-border)] pb-6">
        <div className="space-y-2 max-w-3xl">
          <ProvenanceStrip
            sourceType="Empirical Audit"
            sourceDetail="Independent Scientific Verification & Discrepancy Audit"
            extra={report ? `Run ${report.run_id} · Seed ${report.seed}` : undefined}
          />
          <h1 className="font-display text-3xl font-bold tracking-tight text-[var(--exo-text)] [text-wrap:balance]">
            Methodology, Verification &amp; Scientific Boundaries
          </h1>
          <p className="text-sm leading-relaxed text-[var(--exo-text-secondary)]">
            Transparent engineering and astrophysics documentation covering EXO-SCAN’s 9-stage preprocessing, dataset labeling rules, leakage defenses, and empirical limits verified against NASA archives.
          </p>
        </div>

        <button
          type="button"
          onClick={onStartTour}
          className="inline-flex items-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-4 py-2 text-xs font-medium text-[var(--exo-accent)] hover:border-[var(--exo-accent)] whitespace-nowrap"
        >
          <Compass className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Replay 9-Step Tour</span>
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="observatory-panel p-5 space-y-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-[var(--exo-accent)]" aria-hidden="true" />
            <h2 className="font-display text-base font-semibold text-[var(--exo-text)]">
              Labeling Policy &amp; Evaluation Population
            </h2>
          </div>
          <dl className="space-y-2.5 text-xs">
            <div>
              <dt className="text-[var(--exo-text-muted)]">Source Catalog</dt>
              <dd className="font-mono-tabular text-[var(--exo-text)]">
                {report?.labeling_policy.source_table ?? 'NASA Exoplanet Archive cumulative (q1_q17_dr25_koi)'}
              </dd>
            </div>
            <div>
              <dt className="text-[var(--exo-text-muted)]">Kepler Cumulative Snapshot</dt>
              <dd className="text-[var(--exo-text-secondary)]">
                9,564 total archive KOIs → <span className="font-mono-tabular text-[var(--exo-text)]">2,746 CONFIRMED</span> (37.47%, label 1) +{' '}
                <span className="font-mono-tabular text-[var(--exo-text)]">4,582 FALSE POSITIVE</span> (62.53%, label 0). Exactly{' '}
                <span className="font-mono-tabular text-[var(--exo-text)]">1,977 CANDIDATE</span> rows are excluded from supervised training ground truth.
              </dd>
            </div>
            <div>
              <dt className="text-[var(--exo-text-muted)]">Leakage Columns Stripped</dt>
              <dd className="font-mono-tabular text-[var(--exo-text-secondary)]">
                {report?.labeling_policy.leakage_exclusions.join(', ') ??
                  'koi_pdisposition, koi_score, koi_fpflag_nt, koi_fpflag_ss, koi_fpflag_co, koi_fpflag_ec, koi_tce_plnt_num'}
              </dd>
            </div>
            <div>
              <dt className="text-[var(--exo-text-muted)]">Split Isolation</dt>
              <dd className="text-[var(--exo-text-secondary)]">
                GroupShuffleSplit grouped strictly on host star identifier (<code className="font-mono-tabular">kepid</code>) ensuring zero stars appear across train, validation, and test partitions.
              </dd>
            </div>
          </dl>
        </section>

        <section className="observatory-panel p-5 space-y-3">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-700 dark:text-emerald-300" aria-hidden="true" />
            <h2 className="font-display text-base font-semibold text-[var(--exo-text)]">
              9-Stage Photometric &amp; ML Parity Pipeline
            </h2>
          </div>
          <ol className="space-y-1.5 text-xs leading-relaxed text-[var(--exo-text-secondary)] list-decimal pl-4">
            <li>FITS Binary Table parsing via Astropy (<code className="font-mono-tabular">PDCSAP_FLUX</code> / <code className="font-mono-tabular">SAP_FLUX</code>).</li>
            <li>NaN / non-positive flux removal &amp; monotonic time sorting.</li>
            <li>Mission quality bitmask filtering (Kepler / TESS telemetry flags).</li>
            <li>Median baseline normalization &amp; segment continuity audit.</li>
            <li>Coherent downward dip protection (shields candidate transit floors prior to sigma clipping).</li>
            <li>Upper flare outlier sigma-clipping (removes cosmic rays &amp; stellar flares).</li>
            <li>Gap-aware iterative Savitzky-Golay or running-median stellar continuum detrending.</li>
            <li>Astropy Box Least Squares (BLS) periodogram search + odd-even &amp; secondary depth diagnostics.</li>
            <li>Phase folding &amp; deterministic 3-channel CNN tensor generation (Global, Local Zoom, Odd-Even Diff).</li>
          </ol>
        </section>
      </div>

      <section className="observatory-panel p-6 space-y-4">
        <div className="flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 text-amber-700 dark:text-amber-300" aria-hidden="true" />
          <h2 className="font-display text-lg font-semibold text-[var(--exo-text)]">
            Verified Scientific Caveats &amp; Empirical Boundaries
          </h2>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 text-xs leading-relaxed text-[var(--exo-text-secondary)]">
          <div className="observatory-panel-subtle p-4 space-y-1.5">
            <h3 className="font-semibold text-[var(--exo-text)]">
              1. Multi-Sector Period Limits (TOI-700 Case Study)
            </h3>
            <p>
              In TESS Sector 1 alone (27.88 d span, 18,279 clean cadences after quality filtering), TOI-700 c (period 16.0511 d) executes only one transit inside the sector window. Because single-sector blind BLS caps trial periods at 48% of observation span (~13.38 d), single-sector blind search returns spurious noise pairings (~13.18 d) or sub-harmonics. Stitching Sectors 1, 3, and 4 cleanly recovers 16.0497 d.
            </p>
          </div>

          <div className="observatory-panel-subtle p-4 space-y-1.5">
            <h3 className="font-semibold text-[var(--exo-text)]">
              2. Fair CNN vs. Tabular Benchmark Cohort
            </h3>
            <p>
              Evaluating full-track BLS XGBoost on the 1D-CNN’s 32 held-out light curves causes host-star overlap (21 of 30 CNN test stars exist in full-track train/val splits). True apples-to-apples comparisons use dedicated star-disjoint cohort-matched models (<span className="font-mono-tabular text-[var(--exo-text)]">xgboost_cohort</span> PR-AUC <span className="font-mono-tabular text-[var(--exo-text)]">0.9496</span>; <span className="font-mono-tabular text-[var(--exo-text)]">logistic_regression_cohort</span> <span className="font-mono-tabular text-[var(--exo-text)]">0.9737</span>).
            </p>
          </div>

          <div className="observatory-panel-subtle p-4 space-y-1.5">
            <h3 className="font-semibold text-[var(--exo-text)]">
              3. Base-Rate Shift &amp; Ranking Calibration
            </h3>
            <p>
              Models trained on 37.47% confirmed KOIs assume the pre-vetted Kepler candidate cohort distribution. When applied to blind sky surveys where genuine transiting planets represent &lt;1–5% of stars, Bayes’ rule lowers real posterior planet probability significantly. All ML outputs are marked <code className="font-mono-tabular">is_calibrated_probability: false</code>.
            </p>
          </div>

          <div className="observatory-panel-subtle p-4 space-y-1.5">
            <h3 className="font-semibold text-[var(--exo-text)]">
              4. NASA Open Data Attribution &amp; Reproducibility
            </h3>
            <p>
              Photometry retrieved from STScI MAST (Kepler DOI 10.17909/T9488N; TESS DOI 10.17909/t9-nmc8-f686) and planetary tables from the NASA Exoplanet Archive (Caltech/IPAC, DOI 10.26133/NEA1). Reproducible experiment pipeline:
            </p>
            <div className="mt-1 border border-[var(--exo-border)] bg-[var(--exo-plot-bg)] px-2.5 py-1.5 font-mono-tabular text-[11px] text-[var(--exo-text)] break-all">
              {report?.reproduce_command ?? 'bash exo-scan/scripts/train_ml.sh'}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
