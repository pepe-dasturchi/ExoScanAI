# EXO-SCAN Design System

## 1. Visual Philosophy & Domain Direction
EXO-SCAN is an astronomical data acquisition, transit photometry, and machine learning evaluation workbench built on the **Deep Observatory & Precision Astrophysics** aesthetic:
- **Zero decorative chrome**: Crisp 1px hairlines, restrained flat-step elevation, zero rounded pill badges, zero synthetic pulsing beacons, and strict tabular numerals (`font-variant-numeric: tabular-nums`).
- **Color as scientific meaning**: Color differentiates observational provenance, signal phases, model families, and alert severity—never decoration. Every status indicator pairs color with an explicit geometric symbol (`●`, `▲`, `◆`, `◇`) or label so no state relies on hue alone.
- **Dual Theme Fidelity (Dark Observatory + Accessible Lab Light)**: Both themes define explicit CSS custom properties (`:root` for light, `.dark` for dark) applied directly to layout surfaces, typography, borders, and Plotly chart canvases (`paper_bgcolor`, `plot_bgcolor`, grids, annotations).

---

## 2. Color Tokens (Dark Observatory Default & Accessible Lab Light)

| Semantic Token | CSS Variable | Dark Observatory (`.dark`) | Accessible Lab Light (`:root`) | Contrast / Usage |
| :--- | :--- | :--- | :--- | :--- |
| Canvas Background | `--exo-bg` | `#07090E` | `#F4F7FA` | Primary viewport ground |
| Surface Panel | `--exo-surface` | `#0C111B` | `#FFFFFF` | Cards, tables, chart housings |
| Surface Inset | `--exo-surface-subtle` | `#090D16` | `#EDF2F7` | Table headers, secondary containers |
| Plot Canvas | `--exo-plot-bg` | `#07090E` | `#FAFBFD` | Inner Plotly `plot_bgcolor` |
| Border / Hairline | `--exo-border` | `#1E293B` | `#CBD5E1` | Structural dividers & card borders |
| Border Subtle | `--exo-border-subtle` | `#172030` | `#E2E8F0` | Inner row & grid lines |
| Primary Ink | `--exo-text` | `#E2E8F0` (`~14.2:1` on bg) | `#0F172A` (`~16.4:1` on bg) | Headings, primary values |
| Secondary Ink | `--exo-text-secondary` | `#94A3B8` (`~6.8:1` on bg) | `#475569` (`~6.9:1` on surface) | Subtitles, axis labels, help copy |
| Muted Ink | `--exo-text-muted` | `#64748B` (`~4.5:1` on surface) | `#64748B` (`~4.7:1` on surface) | Metadata units, footnotes |
| Primary Signal (Cyan) | `--exo-accent` | `#06B6D4` / `#22D3EE` | `#0E7490` (`5.2:1` on white) | Observation flux, primary CTAs, BLS spectrum |
| Signal Highlight (Amber) | `--exo-amber` | `#F59E0B` / `#FBBF24` | `#B45309` (`5.0:1` on white) | Folded bin median, predicted epochs, ML benchmarks |
| Verified / Positive | `--exo-emerald` | `#34D399` | `#047857` (`5.4:1` on white) | Zero overlap, confirmed class agreement |
| Alert / Warning | `--exo-rose` | `#FB7185` | `#BE123C` (`5.9:1` on white) | Errors, clipped outliers, divergence alerts |

### Colorblind-Safe Chart Trace Palette (Okabe-Ito / Tol-inspired High Contrast)
- **Observation Series / Raw**: Teal-Cyan (`#06B6D4` dark / `#0E7490` light)
- **Model Fit / Binned Median**: Warm Amber (`#F59E0B` dark / `#B45309` light), distinct solid line vs scatter markers
- **Baseline / Reference Model**: Cool Slate (`#94A3B8` dark / `#475569` light) with dotted stroke (`dash: 'dot'`)
- **Tree Ensemble / Secondary Series**: Royal Blue (`#3B82F6` dark / `#1D4ED8` light) with dashed stroke (`dash: 'dash'`)
- **Anomaly / Clipped Outliers**: Crimson (`#F43F5E` dark / `#BE123C` light) with `x` marker glyphs (non-hue-only)

---

## 3. Typography & Hierarchy
- **Display**: `'Chakra Petch', system-ui, sans-serif` — reserved strictly for page titles (`h1`), section landmarks (`h2`/`h3`), and the `EXO-SCAN` wordmark (`clamp(1.75rem, 2.8vw, 2.5rem)` for hero/headers, tight tracking `-0.02em`).
- **Body**: `'IBM Plex Sans', system-ui, sans-serif` — UI prose, labels, explanations (`14px` base, `1.5–1.6` line height, max measure `65ch`).
- **Telemetry & Code**: `'IBM Plex Mono', ui-monospace, monospace` with `font-variant-numeric: tabular-nums` (`font-mono-tabular`) for all periods, transit depths, PPM noise metrics, scores, confusion counts, timestamps, and FITS filenames.

---

## 4. Layout, Spacing & Elevation
- **Max Content Container**: `max-w-[1440px] mx-auto`.
- **Top Header**: Strictly 3 horizontal zones on desktop (`EXO-SCAN` wordmark · concise single-line links with `whitespace-nowrap` · utility controls `[Take a Tour, Theme Toggle, Analyze Target]`). Never wraps text inside buttons/links.
- **Border Radius**: Crisp instrument edges (`0px` on panels, tables, and action buttons; `2px` only where input clarity benefits).
- **Elevation**: Flat contrast hierarchy (`bg` vs `surface` vs `surface-subtle` separated by 1px solid borders) rather than soft blurred drop shadows (except floating Onboarding Tour spotlight popover for legibility over dark plots).

---

## 5. Motion & Reduced-Motion Discipline
- Interactive state changes animate **only** `color`, `background-color`, `border-color`, `opacity`, and `transform` (`150ms cubic-bezier(0.2, 0, 0, 1)`).
- Never use `transition: all`.
- `@media (prefers-reduced-motion: reduce)` collapses transition and animation durations globally to `0.01ms` and disables smooth scrolling.

---

## 6. Accessibility & Scientific Transparency Contract
- Every visualization lives inside a semantic `<figure>`/`ChartCard` exposing:
  1. Explicit title, dataset/source attribution, and engineering units (`days`, `ppm`, `BTJD/BKJD`, `σ`, `bits`).
  2. Expandable **"What am I looking at?"** guide combining plain-English intuition and rigorous technical notes.
  3. Clear separation between **observed NASA measurements**, **BLS mathematical fits**, **ML ranking scores** (`is_calibrated_probability: false`), and **decision thresholds**.
- Full keyboard accessibility (`Tab`, `Focus-visible` high-contrast cyan outline, `Escape` / `ArrowLeft` / `ArrowRight` inside Onboarding Tour).
