# AGENTS.md — EXO-SCAN Engineering & UX Standards

## 1. Scientific & ML Integrity Rules (Non-Negotiable)
1. **Never fabricate scientific data, predictions, or metrics.** All photometry, BLS spectra, catalog tables, cross-mission evaluations, and inference scores must originate from real NASA MAST/TAP archives or saved model artifacts in `exo-scan/ml/models/artifacts/` and `exo-scan/ml/experiments/runs/`.
2. **Preserve frozen experiment artifacts.** Do not mutate ML training splits (`splits.json`), model weights, or benchmark numbers during UI/UX work.
3. **Truthful probabilistic framing.** Model outputs are candidate ranking scores (`is_calibrated_probability: false`), not Bayesian planet-existence probabilities or exoplanet confirmations. Every inference surface and welcome/docs explainer must display this distinction clearly.
4. **Honest discrepancy disclosures.** Reflect verified findings from `FINAL_DISCREPANCY_AUDIT.md` accurately:
   - Single-sector BLS truncation (`span * 0.48`) can produce single-transit aliases (e.g., `TIC 150428135` Sector 1 returning `13.1837 d` rather than confirmed `TOI-700 c` `16.0511 d`, whereas multi-sector data recovers `16.0497 d`).
   - Direct comparisons against the 32-curve 1D-CNN test cohort must cite cohort-matched baselines (`xgboost_cohort`, `logistic_regression_cohort`), never full-track `bls_xgboost` (which shares 21/30 stars in Train/Validation).
   - Binary `CONFIRMED` vs `FALSE POSITIVE` evaluation excludes `1,977` unvetted `CANDIDATE`s and reflects a `37.47%` positive class balance rather than blind survey prevalence.

---

## 2. Vercel Web Interface & Apple HIG UX Guidelines
1. **Immediate Clarity & Progressive Disclosure**: First-time visitors start on an informative Welcome landing experience with a clear pipeline narrative, interactive real-data preview, plain-English + technical guidance, and an accessible auto-launched (dismissible & replayable) 9-step Onboarding Tour.
2. **Zero UI Slop**:
   - No rounded pill metadata chips, no `//` eyebrows, no synthetic pulsing telemetry dots, and no `border-l-4` accent bars.
   - Maintain crisp 1px borders, generous whitespace, and tabular numerals (`font-mono-tabular`) for all aligned numbers.
3. **Top Navigation & Wrapping Contract**:
   - Single-line links (`whitespace-nowrap`), concise labels, 3-zone header layout (`Wordmark`, `Primary Links`, `Actions`).
   - Primary action buttons must never wrap across lines on desktop (`>=1280px`) or tablet viewports.
4. **Accessible Dual Theme (`dark` + `light`)**:
   - Implement `@custom-variant dark (&:where(.dark, .dark *));` using semantic CSS custom properties (`--exo-*`), never CSS `filter: invert()` hacks.
   - Sync Plotly chart layouts dynamically with the active theme and enforce >= 4.5:1 WCAG AA text contrast.
5. **Restrained Motion & Keyboard Ergonomics**:
   - Animate only `transform` and `opacity` (plus crisp color transitions where needed); **never** use `transition: all`.
   - Honor `@media (prefers-reduced-motion: reduce)`.
   - Ensure every interactive dialog/tour supports `Escape` and keyboard arrow/tab traversal with visible focus outlines (`:focus-visible`).

---

## 3. Repository & Build Verification Protocol
- Frontend entry: `/src/App.tsx`, Tailwind v4 tokens in `/src/index.css`, Vite proxy/FastAPI worker via `/server.ts` on port `3000`.
- Python environment: `/tmp/exoscan-venv/bin/python` fallback wired in `/server.ts` and `exo-scan/scripts/*.sh` (never install `.venv` inside FUSE `/app/applet`).
- Always verify changes before completion:
  1. Unit + HTTP E2E tests (`bash exo-scan/scripts/test.sh` and `RUN_E2E_TESTS=1 bash exo-scan/scripts/test.sh`).
  2. Co-execute `compile_applet` and `lint_applet`.
  3. Restart dev server (`restart_dev_server`) and confirm zero runtime/HTTP errors across all pages and themes.
