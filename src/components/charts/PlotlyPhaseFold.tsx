import { useEffect, useRef } from 'react';
import { useTheme } from '../../lib/theme';
import type { PhaseFoldedResult, TransitInspectionResult } from '../../types/exoscan';
import ChartCard from '../ui/ChartCard';

interface PlotlyPhaseFoldProps {
  phaseFolded: PhaseFoldedResult | null | undefined;
  inspection: TransitInspectionResult | null | undefined;
}

export default function PlotlyPhaseFold({ phaseFolded, inspection }: PlotlyPhaseFoldProps) {
  const elRef = useRef<HTMLDivElement | null>(null);
  const { plotlyTheme } = useTheme();

  useEffect(() => {
    let active = true;
    const node = elRef.current;
    if (!node || !phaseFolded || phaseFolded.phase.length === 0) return;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active || !elRef.current) return;
      const Plotly =
        (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ??
        PlotlyModule;

      const halfDurPhase =
        inspection && inspection.period_days > 0
          ? Math.min(0.18, Math.max(0.004, inspection.duration_hours / 24 / inspection.period_days / 2))
          : 0.03;

      const shapes: Partial<Plotly.Shape>[] = [
        {
          type: 'rect',
          x0: -halfDurPhase,
          x1: halfDurPhase,
          y0: 0,
          y1: 1,
          yref: 'paper',
          fillcolor: plotlyTheme.cyanFill,
          line: { width: 1, color: plotlyTheme.cyan, dash: 'dot' },
        },
      ];

      const annotations: Partial<Plotly.Annotation>[] = [];
      if (inspection && inspection.depth_ppm > 0) {
        const expectedFloor = 1.0 - inspection.depth_ppm / 1e6;
        shapes.push({
          type: 'line',
          x0: -halfDurPhase * 2.2,
          x1: halfDurPhase * 2.2,
          y0: expectedFloor,
          y1: expectedFloor,
          line: { width: 1.2, color: plotlyTheme.emerald, dash: 'dash' },
        });
        annotations.push({
          x: halfDurPhase * 2.2,
          y: expectedFloor,
          xanchor: 'left',
          xshift: 4,
          text: `Depth ${inspection.depth_ppm.toFixed(0)} ppm`,
          showarrow: false,
          font: { color: plotlyTheme.emerald, size: 10 },
        });
      }

      void Plotly.react(
        elRef.current,
        [
          {
            x: phaseFolded.phase,
            y: phaseFolded.flux,
            type: 'scattergl',
            mode: 'markers',
            name: 'Unbinned Observed Cadences',
            marker: { size: 3, color: plotlyTheme.scatterNeutral },
            hovertemplate: 'Phase: %{x:.4f}<br>Flux: %{y:.6f}<extra></extra>',
          },
          {
            x: phaseFolded.bin_centers,
            y: phaseFolded.bin_median_flux,
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Phase-Binned Median (±SE)',
            line: { color: plotlyTheme.amber, width: 2.2 },
            marker: { size: 5, color: plotlyTheme.amber },
            error_y: {
              type: 'data',
              array: phaseFolded.bin_std_err,
              visible: true,
              color: plotlyTheme.amberFill,
              thickness: 1,
            },
          },
        ],
        {
          paper_bgcolor: plotlyTheme.paperBg,
          plot_bgcolor: plotlyTheme.plotBg,
          font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
          margin: { t: 28, r: 20, b: 48, l: 74 },
          legend: { orientation: 'h', y: 1.13, x: 0, font: { size: 10 } },
          xaxis: {
            title: {
              text: `Orbital Phase (P = ${phaseFolded.period_days.toFixed(5)} d · T0 = ${phaseFolded.epoch_bjd.toFixed(3)})`,
              standoff: 10,
            },
            range: [-0.5, 0.5],
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          yaxis: {
            title: { text: 'Detrended Normalized Flux', standoff: 10 },
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          shapes,
          annotations,
          hovermode: 'closest',
        },
        { responsive: true, displaylogo: false },
      );
    });

    const ro = new ResizeObserver(() => {
      if (!elRef.current) return;
      void import('plotly.js-dist-min').then((m) => {
        const P = (m as unknown as { default?: typeof import('plotly.js-dist-min') }).default ?? m;
        if (elRef.current) P.Plots.resize(elRef.current);
      });
    });
    ro.observe(node);

    return () => {
      active = false;
      ro.disconnect();
    };
  }, [phaseFolded, inspection, plotlyTheme]);

  if (!phaseFolded || phaseFolded.phase.length === 0) {
    return (
      <ChartCard
        title="Phase-Folded Transit Profile"
        subtitle="Stacked light curve folded onto one orbital cycle around transit center (Phase 0.0)"
      >
        <div className="flex h-[300px] items-center justify-center bg-[var(--exo-surface-subtle)] p-6 text-xs text-[var(--exo-text-secondary)]">
          No phase-folded transit profile computed yet. Run detection analysis with BLS or a target period.
        </div>
      </ChartCard>
    );
  }

  return (
    <ChartCard
      title="Phase-Folded Transit Profile"
      subtitle="All orbital cycles stacked around Phase 0.0 to boost signal-to-noise"
      badgeText={inspection ? `Dur ${inspection.duration_hours.toFixed(2)} hr` : undefined}
      guide={{
        plainEnglish:
          'Phase folding stacks every repeated orbit on top of one another around phase 0.0 so faint dips become clearly visible above individual measurement noise.',
        howToRead:
          'Planetary transits typically form a crisp, flat-bottomed "U" shape inside the shaded transit window at phase 0.0. Sharp deep "V" shapes or secondary dips near phase ±0.5 can signal eclipsing binary stars.',
        observationVsModel:
          'Grey scatter points are individual spacecraft observations; the connected amber curve shows binned medians; the dashed green line & shaded window mark BLS-estimated depth and ingress–egress duration.',
        technicalNote:
          'Odd/Even transit depth sigma checks whether alternating eclipses have equal depth (planets do; grazing/blended binaries often alternate shallow/deep).',
      }}
      footer={
        <>
          <span className="font-mono-tabular">
            Transit window shaded around Phase 0.0 · {phaseFolded.bin_centers.length} phase bins
          </span>
          {inspection && (
            <span className="font-mono-tabular">
              Odd/Even Delta:{' '}
              {inspection.odd_even_diff_sigma !== null
                ? `${inspection.odd_even_diff_sigma.toFixed(2)}σ`
                : 'Insufficient cycles'}
            </span>
          )}
        </>
      }
    >
      <div ref={elRef} className="h-[300px] w-full cursor-crosshair" />
    </ChartCard>
  );
}
