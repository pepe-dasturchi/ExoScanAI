import { useEffect, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, ChevronDown, ChevronUp, Compass, X } from 'lucide-react';

export interface TourStep {
  id: string;
  title: string;
  concept: string;
  plainEnglish: string;
  whyItMatters: string;
  technicalDetail: string;
  recommendedPage?: 'welcome' | 'overview' | 'targets' | 'analysis' | 'evaluation' | 'docs';
  ctaLabel?: string;
}

const TOUR_STEPS: TourStep[] = [
  {
    id: 'observatory-welcome',
    title: 'Welcome to the EXO-SCAN Observatory',
    concept: 'Real NASA Space-Telescope Data, Zero Synthetic Demos',
    plainEnglish:
      'EXO-SCAN is an open scientific workbench for discovering and vetting repeating planet transit signals using live observations from NASA’s Kepler and TESS space telescopes.',
    whyItMatters:
      'Every light curve, FITS observation, and machine-learning weight in this interface comes from public STScI MAST archives and the NASA Exoplanet Archive—nothing is faked or hardcoded.',
    technicalDetail:
      'Queries NASA Exoplanet Archive TAP services and STScI MAST CAOM FITS products with SHA-256 provenance manifests.',
    recommendedPage: 'welcome',
  },
  {
    id: 'transit-photometry',
    title: 'How Astronomers Spot Worlds: Transit Photometry',
    concept: 'Tiny Periodic Shadows Measured Over Time',
    plainEnglish:
      'When an exoplanet passes directly between its star and a telescope, it blocks a small fraction of starlight (often just 0.01% to 1%). Tracking brightness over time turns that eclipse into a repeating downward dip.',
    whyItMatters:
      'Deeper dips suggest larger planets relative to the star, while a flat U-shaped bottom vs. a sharp V-shaped bottom helps distinguish planets from grazing binary stars.',
    technicalDetail:
      'Transit depth δ ≈ (R_p / R_*)²; Kepler long-cadence frames integrate every 29.4 minutes while TESS SPOC captures 2-minute or multi-minute cadences.',
    recommendedPage: 'welcome',
  },
  {
    id: 'detrending-noise',
    title: 'Filtering Stellar Rotation & Spacecraft Noise',
    concept: 'Separating Slow Starlight Waves from Fast Transits',
    plainEnglish:
      'Real stars aren’t steady light bulbs—rotating starspots, thermal telescope drifts, and thruster firings create waves and spikes that easily drown out a tiny planetary shadow.',
    whyItMatters:
      'EXO-SCAN first masks bad spacecraft flags, clips cosmic-ray flares, and fits a smooth continuum curve while automatically protecting coherent downward dips from being flattened away.',
    technicalDetail:
      'Gap-aware iterative Savitzky-Golay or running-median detrending plus multi-stage outlier protection verified against CDPP 6.5-hour noise reduction.',
    recommendedPage: 'analysis',
    ctaLabel: 'Jump to Signal Analysis',
  },
  {
    id: 'bls-periodogram',
    title: 'Finding the Beat: Box Least Squares (BLS)',
    concept: 'Testing Hundreds of Trial Orbital Periods',
    plainEnglish:
      'BLS slides a mathematical "box" across hundreds of trial periods to test which repeating rhythm aligns periodic dips most strongly—like locking onto a faint lighthouse flash in heavy static.',
    whyItMatters:
      'Notice a key physical boundary: a single observation sector caps blind search periods at roughly 48% of the time span. A longer planet orbit (like TOI-700 c at 16.05 days in a 27.9-day sector) requires stitching multiple sectors.',
    technicalDetail:
      'Astropy BoxLeastSquares computes box variance / SDE across candidate frequencies; harmonics at P/2 or 2P appear when single transits or odd-even dips coincide.',
    recommendedPage: 'analysis',
  },
  {
    id: 'phase-folding',
    title: 'Stacking Orbits: Phase-Folded Vetting',
    concept: 'Boosting Signal & Catching Binary Star Impostors',
    plainEnglish:
      'Once a candidate period is found, every orbit is wrapped around phase 0.0 and averaged. Stacking dozens of faint transits builds a sharp high-SNR profile—and reveals eclipsing binary traps.',
    whyItMatters:
      'Two quick physical checks catch false alarms: if odd-numbered transits are deeper than even ones, you may be looking at two stars orbiting each other; a secondary dip near phase 0.5 points to a glowing companion.',
    technicalDetail:
      'Measures odd_depth_ppm, even_depth_ppm, odd_even_diff_sigma, secondary_depth_ppm, and binned median phase profiles with standard errors.',
    recommendedPage: 'analysis',
  },
  {
    id: 'dual-track-ml',
    title: 'Dual-Track Machine Learning Triage',
    concept: 'Physical Summary Observables + 3-Channel 1D-CNN',
    plainEnglish:
      'EXO-SCAN evaluates candidates through two complementary lenses: classical tabular models (Logistic Regression, Random Forest, XGBoost) reading physical measurements, and a PyTorch 1D-CNN reading the folded light curve shape directly.',
    whyItMatters:
      'Tabular models expose exact feature weights (such as transit SNR and duration-to-period ratio), while the CNN inspects odd-even asymmetry and ingress slope directly in time-series arrays.',
    technicalDetail:
      'Blind 9-feature BLS photometric track enforces exact train-inference parity by stripping catalog-only geometric fit columns like koi_impact and koi_ror.',
    recommendedPage: 'evaluation',
    ctaLabel: 'Open Model Evaluation',
  },
  {
    id: 'ranking-vs-probability',
    title: 'Reading Scores Honestly: Ranking vs. True Probability',
    concept: 'Uncalibrated Scores Are Triage Aids, Not Confirmations',
    plainEnglish:
      'An AI score of 0.90 does NOT mean there is a 90% chance a star has a real planet. It means the signal looks statistically similar to previously confirmed KOIs inside our training cohort.',
    whyItMatters:
      'Blind telescope surveys find true transiting planets far less than 5% of the time, whereas NASA’s pre-vetted KOI catalog contains ~37.5% confirmed planets. Platt scaling improves score reliability, but spectroscopy or high-res imaging is still required to confirm planets.',
    technicalDetail:
      'Kepler training cohort: 2,746 CONFIRMED (37.47%) vs. 4,582 FALSE POSITIVE (62.53%); 1,977 CANDIDATE rows are strictly excluded from training ground truth.',
    recommendedPage: 'evaluation',
  },
  {
    id: 'leakage-and-tess',
    title: 'Star-Grouped Splits & Cross-Mission Reality',
    concept: 'Why Kepler Accuracy Drops Zero-Shot on TESS',
    plainEnglish:
      'Multiple planets often orbit the same star, so splitting rows randomly leaks stellar signatures into test scores. Grouping splits strictly by host star keeps evaluations honest—and testing Kepler models on TESS reveals real domain shift.',
    whyItMatters:
      'Zero-shot evaluation across 2,712 non-Kepler TESS TOIs sees PR-AUC drop from ~0.936 on Kepler to ~0.718 on TESS because TESS uses shorter sectors and larger camera pixels.',
    technicalDetail:
      'Zero cross-split host overlap enforced on kepid; TESS cross-mission benchmark filters out spatial overlaps inside the Kepler footprint.',
    recommendedPage: 'evaluation',
  },
  {
    id: 'start-exploring',
    title: 'Ready to Inspect Your First Star',
    concept: 'Start with Target Search or Blind Signal Analysis',
    plainEnglish:
      'Pick a classic benchmark target like Kepler-10, search thousands of NASA KOIs, or replay real MAST light curves inside Signal Analysis. Every figure includes a "What am I looking at?" guide.',
    whyItMatters:
      'You can reopen this guided tour at any time from the "Take a Tour" button in the top navigation bar.',
    technicalDetail:
      'Recommended starter query: "Kepler-10" (Target Search) -> Signal Analysis -> Model Evaluation.',
    recommendedPage: 'targets',
    ctaLabel: 'Go to Target Search',
  },
];

interface OnboardingTourProps {
  isOpen: boolean;
  onClose: (completed: boolean) => void;
  onJumpToPage: (page: 'welcome' | 'overview' | 'targets' | 'analysis' | 'evaluation' | 'docs') => void;
}

export default function OnboardingTour({
  isOpen,
  onClose,
  onJumpToPage,
}: OnboardingTourProps) {
  const [stepIndex, setStepIndex] = useState(0);
  const [showTechnical, setShowTechnical] = useState(false);

  useEffect(() => {
    if (isOpen) {
      setStepIndex(0);
      setShowTechnical(false);
    }
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose(false);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        if (stepIndex < TOUR_STEPS.length - 1) {
          setStepIndex((i) => i + 1);
          setShowTechnical(false);
        } else {
          onClose(true);
        }
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        if (stepIndex > 0) {
          setStepIndex((i) => i - 1);
          setShowTechnical(false);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, stepIndex, onClose]);

  if (!isOpen) return null;

  const step = TOUR_STEPS[stepIndex];
  const progressPct = Math.round(((stepIndex + 1) / TOUR_STEPS.length) * 100);
  const isFirst = stepIndex === 0;
  const isLast = stepIndex === TOUR_STEPS.length - 1;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="onboarding-tour-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-[2px]"
    >
      <div className="observatory-panel w-full max-w-2xl shadow-2xl">
        <div className="flex items-center justify-between gap-4 border-b border-[var(--exo-border)] px-6 py-4">
          <div className="flex items-center gap-2.5">
            <Compass className="h-4 w-4 text-[var(--exo-accent)]" aria-hidden="true" />
            <span className="font-mono-tabular text-xs font-semibold text-[var(--exo-accent)]">
              Step {stepIndex + 1} of {TOUR_STEPS.length}
            </span>
            <span aria-hidden="true" className="text-[var(--exo-text-muted)]">·</span>
            <span className="text-xs text-[var(--exo-text-secondary)]">EXO-SCAN Guided Tour</span>
          </div>

          <button
            type="button"
            onClick={() => onClose(false)}
            aria-label="Close guided tour"
            className="inline-flex items-center gap-1 border border-[var(--exo-border)] px-2.5 py-1 text-xs text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)] whitespace-nowrap"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Skip</span>
          </button>
        </div>

        <div className="h-1 w-full bg-[var(--exo-surface-subtle)]">
          <div
            className="h-full bg-[var(--exo-accent)] transition-[width] duration-200"
            style={{ width: `${progressPct}%` }}
          />
        </div>

        <div className="space-y-4 px-6 py-6">
          <div>
            <div className="font-mono-tabular text-xs uppercase tracking-wider text-amber-700 dark:text-amber-300">
              {step.concept}
            </div>
            <h2
              id="onboarding-tour-title"
              className="font-display mt-1 text-2xl font-bold tracking-tight text-[var(--exo-text)] [text-wrap:balance]"
            >
              {step.title}
            </h2>
          </div>

          <p className="text-sm leading-relaxed text-[var(--exo-text)]">{step.plainEnglish}</p>

          <div className="observatory-panel-subtle p-4 text-xs leading-relaxed text-[var(--exo-text-secondary)]">
            <strong className="text-[var(--exo-text)]">Why It Matters: </strong>
            {step.whyItMatters}
          </div>

          <div>
            <button
              type="button"
              aria-expanded={showTechnical}
              onClick={() => setShowTechnical((v) => !v)}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--exo-accent)] hover:underline"
            >
              <span>{showTechnical ? 'Hide Technical Note' : 'Show Technical & Physics Details'}</span>
              {showTechnical ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
            {showTechnical && (
              <div className="mt-2 border border-[var(--exo-border)] bg-[var(--exo-plot-bg)] px-3.5 py-2.5 font-mono-tabular text-xs leading-relaxed text-[var(--exo-text-secondary)]">
                {step.technicalDetail}
              </div>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] px-6 py-4">
          <div className="flex items-center gap-2">
            {step.recommendedPage && step.ctaLabel && (
              <button
                type="button"
                onClick={() => {
                  onJumpToPage(step.recommendedPage!);
                  onClose(true);
                }}
                className="border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3 py-1.5 text-xs font-medium text-[var(--exo-accent)] hover:border-[var(--exo-accent)] whitespace-nowrap"
              >
                {step.ctaLabel}
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isFirst}
              onClick={() => {
                setStepIndex((i) => Math.max(0, i - 1));
                setShowTechnical(false);
              }}
              className="inline-flex items-center gap-1.5 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3.5 py-1.5 text-xs font-medium text-[var(--exo-text)] disabled:opacity-40 whitespace-nowrap"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Back</span>
            </button>

            {isLast ? (
              <button
                type="button"
                onClick={() => onClose(true)}
                className="inline-flex items-center gap-1.5 bg-[var(--exo-accent)] px-4 py-1.5 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)] whitespace-nowrap"
              >
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Finish Tour</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => {
                  setStepIndex((i) => Math.min(TOUR_STEPS.length - 1, i + 1));
                  setShowTechnical(false);
                }}
                className="inline-flex items-center gap-1.5 bg-[var(--exo-accent)] px-4 py-1.5 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)] whitespace-nowrap"
              >
                <span>Next</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
