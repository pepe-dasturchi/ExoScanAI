# EXO-SCAN UX & Visual Architecture Implementation Report

**Date:** 2026-12-11  
**Scope:** End-to-end UX architecture, guided onboarding tour, interactive chart redesign, dual Light/Dark scientific observatory theme, and scientific honesty safeguards across the EXO-SCAN frontend workbench.

---

## 1. Architectural & Navigation Consolidation

The previous multi-tab navigation bar placed Target Explorer and Candidate Catalog apart, and separated Live Inference (`AI Lab`) from Benchmarks & Cross-Mission Testing (`Research Center`), without an onboarding entry point for new astronomers or ML engineers.

EXO-SCAN now structures navigation into six concise, single-line top-level destinations inside `AppShell.tsx`:

1. **`Welcome` (`#welcome`)**: Full-width landing showcase introducing EXO-SCAN's capabilities, interactive 6-stage NASA-to-ML workflow diagram, live held-out Kepler MAST sample inspector (`mlReport.lightcurve_cnn_track.sample_views`), and verified analytical boundaries.
2. **`Overview` (`#overview`)**: Live backend holdings telemetry, cached MAST FITS provenance table, active session activity feed, and direct launch buttons.
3. **`Targets` (`#targets` / legacy `#candidates`)**: Unified **`TargetSearchPage`** pairing the `Star & FITS Resolver` tab and the `KOI Candidate Table` tab alongside a crisp KOI disposition glossary (`CONFIRMED`, `FALSE POSITIVE`, `CANDIDATE`).
4. **`Analysis` (`#analysis`)**: Interactive 9-stage calibration sidebar + live Plotly WebGL light-curve canvas, BLS periodogram, phase-folded profile, before/after detrending comparison, and telemetry audit tables (plus a TESS single-sector period ceiling advisory).
5. **`Models` (`#evaluation` / legacy `#ai-lab`, `#research`)**: Unified **`ModelEvaluationPage`** combining three tabs:
   - `Live Target Vetting` (real inference execution against saved weights + uncertainty CI + Platt estimates + calibration caveat banner)
   - `Benchmarks & Calibration` (star-grouped split counts, cohort fairness warning from `FINAL_DISCREPANCY_AUDIT.md`, Precision-Recall curves, CNN convergence loss, and Platt Raw vs. Recalibrated ECE/Brier bar comparisons)
   - `Cross-Mission TESS` (zero-shot transfer metrics across 2,712 non-Kepler TOIs + Kepler-vs-TESS bar comparisons)
6. **`Docs` (`#docs`)**: `MethodologyDocsPage` documenting labeling boundaries (`7,328` labeled KOIs / `1,977` excluded `CANDIDATE` rows), `TOI-700 c` multi-sector BLS limits, prevalence base-rate caveats, reproducible training CLI, and official NASA/STScI attribution DOIs.

Backward compatibility with all legacy hash URLs (`#overview`, `#targets`, `#candidates`, `#analysis`, `#ai-lab`, `#research`) is preserved in `App.tsx`.

---

## 2. Guided Interactive Onboarding Tour

Implemented in `src/components/onboarding/OnboardingTour.tsx`:

- **First-Visit Persistence:** Auto-launches once for first-time visitors via `localStorage` key `exoscan_tour_completed_v1` and remains replayable anytime from **"Take a Tour"** in the header or **"Launch 9-Step Guided Tour"** on the Welcome view.
- **9 Educational Steps:** Progressively introduces: (1) Real NASA Archive Provenance, (2) Transit Photometry Dip Geometry, (3) Stellar Noise & Transit-Protected Detrending, (4) Box Least Squares Periodograms & Single-Sector Ceilings, (5) Phase-Folding & Eclipsing Binary Vetting, (6) Dual-Track Tabular + 1D-CNN Architecture, (7) Cohort Ranking Scores vs. True Probabilities, (8) Star-Grouped Splits & Cross-Mission TESS Shift, and (9) Recommended Starter Queries.
- **Accessibility & Ergonomics:** Full keyboard navigation (`ArrowLeft`, `ArrowRight`, `Escape`), explicit `Step X of 9` readout + visual progress bar, expandable technical astrophysics notes without cluttering plain-English copy, and direct stage jump links.

---

## 3. Chart Readability & "What am I looking at?" Guides

All scientific figures (`PlotlyLightCurveWithMarkers`, `PlotlyPeriodogram`, `PlotlyPhaseFold`, `PlotlyFeatureImportance`, `PlotlyBeforeAfter`, and `PlotlyMlCharts`) now render inside a standardized `ChartCard` frame (`src/components/ui/ChartCard.tsx`):

- **`ResizeObserver` + Responsive Margins:** Plots resize cleanly across desktop, tablet, and sidebar toggles without text clipping or overflowing tick labels.
- **Expandable Interpretation Guides:** Each chart includes a `"What am I looking at?"` disclosure explaining plain-English meaning, how to read axes/markers, and clearly distinguishing raw spacecraft observations from algorithmic model fits.
- **Zero Fabricated Visualization Data:** Added calibration (Raw vs. Platt ECE/Brier) and cross-mission (Kepler vs. TESS PR-AUC) charts read strictly from real `evaluation_report.json` outputs.

---

## 4. Dual Observatory Dark & Light Themes

Implemented via `ThemeProvider` (`src/lib/theme.tsx`), Tailwind v4 `@custom-variant dark` (`src/index.css`), and pre-mount flicker prevention (`index.html`):

- Persists user choice in `localStorage` under `exoscan_theme_v1` (default `'dark'`).
- Dynamically updates both HTML/CSS custom properties (`--exo-bg`, `--exo-surface`, `--exo-border`, `--exo-text`, `--exo-accent`) and every interactive Plotly chart palette (`paper_bgcolor`, `plot_bgcolor`, axes gridlines, marker/trace contrast).
- Honors `prefers-reduced-motion: reduce`, enforces tabular numerals (`font-mono-tabular`), preserves non-color glyphs (`●`, `◆`, `▲`), and keeps single-line controls uncluttered.

---

## 5. Scientific & Quantitative Integrity Verification

- Zero modifications were made to backend Python signal processing (`exo-scan/backend/app/preprocessing/`), ML model architectures, training splits (`splits.json`), hyperparameters (`baseline_config.yaml`), or saved model weights/reports (`latest/`).
- Every metric shown on the Welcome view, Model Evaluation tabs, and Methodology docs reflects audited `evaluation_report.json` measurements and verified `FINAL_DISCREPANCY_AUDIT.md` boundaries.
