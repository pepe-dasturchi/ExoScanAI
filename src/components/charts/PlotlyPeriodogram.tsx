import { useEffect, useRef } from 'react';
import { useTheme } from '../../lib/theme';
import type { BlsPeriodogram } from '../../types/exoscan';
import ChartCard from '../ui/ChartCard';

interface PlotlyPeriodogramProps {
  periodogram: BlsPeriodogram | null | undefined;
  activePeriodDays?: number | null;
}

export default function PlotlyPeriodogram({
  periodogram,
  activePeriodDays,
}: PlotlyPeriodogramProps) {
  const elRef = useRef<HTMLDivElement | null>(null);
  const { plotlyTheme } = useTheme();

  useEffect(() => {
    let active = true;
    const node = elRef.current;
    if (!node || !periodogram || periodogram.periods_days.length === 0) return;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active || !elRef.current) return;
      const Plotly =
        (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ??
        PlotlyModule;

      const peakP = activePeriodDays ?? periodogram.best_period_days;

      void Plotly.react(
        elRef.current,
        [
          {
            x: periodogram.periods_days,
            y: periodogram.power,
            type: 'scatter',
            mode: 'lines',
            name: 'BLS Detection Power',
            line: { color: plotlyTheme.cyan, width: 1.8 },
            fill: 'tozeroy',
            fillcolor: plotlyTheme.cyanFill,
            hovertemplate: 'Trial Period: %{x:.5f} d<br>BLS Power: %{y:.5f}<extra></extra>',
          },
        ],
        {
          paper_bgcolor: plotlyTheme.paperBg,
          plot_bgcolor: plotlyTheme.plotBg,
          font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
          margin: { t: 24, r: 20, b: 48, l: 68 },
          xaxis: {
            title: { text: 'Trial Orbital Period (days)', standoff: 10 },
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          yaxis: {
            title: { text: 'BLS Detection Power (SDE / Box Variance)', standoff: 10 },
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          shapes: peakP
            ? [
                {
                  type: 'line',
                  x0: peakP,
                  x1: peakP,
                  y0: 0,
                  y1: 1,
                  yref: 'paper',
                  line: { color: plotlyTheme.amber, width: 1.6, dash: 'dash' },
                },
              ]
            : [],
          annotations: peakP
            ? [
                {
                  x: peakP,
                  y: 0.95,
                  yref: 'paper',
                  text: `Selected Peak P = ${peakP.toFixed(4)} d`,
                  showarrow: false,
                  xanchor: peakP > (periodogram.periods_days.at(-1) ?? peakP) * 0.72 ? 'right' : 'left',
                  xshift: peakP > (periodogram.periods_days.at(-1) ?? peakP) * 0.72 ? -8 : 8,
                  font: { color: plotlyTheme.amber, size: 10 },
                },
              ]
            : [],
          hovermode: 'x unified',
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
  }, [periodogram, activePeriodDays, plotlyTheme]);

  if (!periodogram || periodogram.periods_days.length === 0) {
    return (
      <ChartCard
        title="Box Least Squares (BLS) Periodogram"
        subtitle="Periodic box-transit power spectrum across trial orbital periods"
      >
        <div className="flex h-[300px] items-center justify-center bg-[var(--exo-surface-subtle)] p-6 text-xs text-[var(--exo-text-secondary)]">
          Enable BLS Period Search in the calibration controls to compute the Box Least Squares spectrum.
        </div>
      </ChartCard>
    );
  }

  return (
    <ChartCard
      title="Box Least Squares (BLS) Periodogram"
      subtitle="Model signal strength across candidate orbital periods"
      badgeText={`Best P = ${periodogram.best_period_days.toFixed(4)} d`}
      guide={{
        plainEnglish:
          'BLS tests hundreds of candidate orbital periods to see which repeating rhythm makes dips line up most strongly—like finding the beat frequency of a blinking lighthouse.',
        howToRead:
          'A sharp, tall isolated spike above a flat baseline signals a strong periodic repeating dip. Low, nearly flat competing peaks indicate weak signal-to-noise or single-transit ambiguity.',
        observationVsModel:
          'This curve is a mathematical period-search score computed from the detrended light curve. Single-sector searches cap at ~48% of observation span—longer periods require stitching multiple sectors/quarters.',
        technicalNote:
          'Smaller peaks at P/2 or 2P are common orbital harmonics/sub-harmonics.',
      }}
      footer={
        <>
          <span className="font-mono-tabular">
            Best BLS Period: {periodogram.best_period_days.toFixed(6)} d · Peak Power:{' '}
            {periodogram.best_power.toFixed(5)}
          </span>
          <span>{periodogram.engine ?? 'BLS Periodogram'}</span>
        </>
      }
    >
      <div ref={elRef} className="h-[300px] w-full cursor-crosshair" />
    </ChartCard>
  );
}
