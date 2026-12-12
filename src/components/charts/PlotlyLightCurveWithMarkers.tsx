import { useEffect, useMemo, useRef } from 'react';
import { useTheme } from '../../lib/theme';
import type { PreprocessingResult, TransitInspectionResult } from '../../types/exoscan';
import ChartCard from '../ui/ChartCard';

interface PlotlyLightCurveWithMarkersProps {
  preprocessing: PreprocessingResult;
  showMarkers: boolean;
  viewMode: 'detrended' | 'pre_detrend';
  controls?: React.ReactNode;
}

export default function PlotlyLightCurveWithMarkers({
  preprocessing,
  showMarkers,
  viewMode,
  controls,
}: PlotlyLightCurveWithMarkersProps) {
  const elRef = useRef<HTMLDivElement | null>(null);
  const { plotlyTheme } = useTheme();

  const transitTimes = useMemo(() => {
    const ti: TransitInspectionResult | null = preprocessing.transit_inspection;
    if (!showMarkers || !ti || ti.period_days <= 0 || preprocessing.processed_time.length === 0) {
      return [] as number[];
    }
    const tMin = preprocessing.processed_time[0];
    const tMax = preprocessing.processed_time[preprocessing.processed_time.length - 1];
    const p = ti.period_days;
    const t0 = ti.epoch_bjd;
    const kStart = Math.floor((tMin - t0) / p);
    const kEnd = Math.ceil((tMax - t0) / p);
    const out: number[] = [];
    for (let k = kStart; k <= kEnd && out.length < 180; k += 1) {
      const tk = t0 + k * p;
      if (tk >= tMin && tk <= tMax) {
        out.push(tk);
      }
    }
    return out;
  }, [preprocessing, showMarkers]);

  useEffect(() => {
    let active = true;
    const node = elRef.current;
    if (!node) return;

    const ySeries =
      viewMode === 'detrended' ? preprocessing.processed_flux : preprocessing.pre_detrend_flux;
    const yTitle =
      preprocessing.config.normalization_mode === 'ppm'
        ? viewMode === 'detrended'
          ? 'Detrended Flux (ppm)'
          : 'Normalized Flux (ppm)'
        : viewMode === 'detrended'
          ? 'Detrended Relative Flux'
          : 'Normalized Pre-Detrend Flux';

    const markerMinY = ySeries.length > 0 ? Math.min(...ySeries) : 0.99;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active || !elRef.current) return;
      const Plotly =
        (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ??
        PlotlyModule;

      const traces: Record<string, unknown>[] = [
        {
          x: preprocessing.processed_time,
          y: ySeries,
          type: 'scattergl',
          mode: 'markers',
          name: viewMode === 'detrended' ? 'Observed Flux (Detrended)' : 'Observed Flux (Pre-Detrend)',
          marker: { size: 3.5, color: plotlyTheme.cyan, opacity: 0.85 },
          hovertemplate: 'Time: %{x:.5f}<br>Flux: %{y:.6f}<extra></extra>',
        },
      ];

      if (viewMode === 'pre_detrend' && preprocessing.trend_model.length > 0) {
        traces.push({
          x: preprocessing.processed_time,
          y: preprocessing.trend_model,
          type: 'scatter',
          mode: 'lines',
          name: 'Estimated Stellar Trend (Model)',
          line: { color: plotlyTheme.amber, width: 2 },
        });
      }

      if (transitTimes.length > 0) {
        traces.push({
          x: transitTimes,
          y: transitTimes.map(() => markerMinY),
          type: 'scatter',
          mode: 'markers',
          name: 'BLS Predicted Epochs',
          marker: {
            symbol: 'triangle-up',
            size: 8,
            color: plotlyTheme.amber,
          },
          hovertemplate: 'Predicted Transit Midpoint: %{x:.5f}<extra></extra>',
        });
      }

      void Plotly.react(
        elRef.current,
        traces as Plotly.Data[],
        {
          paper_bgcolor: plotlyTheme.paperBg,
          plot_bgcolor: plotlyTheme.plotBg,
          font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
          margin: { t: 28, r: 20, b: 48, l: 74 },
          legend: { orientation: 'h', y: 1.13, x: 0, font: { size: 10 } },
          xaxis: {
            title: {
              text: `Time (${preprocessing.mission === 'TESS' ? 'BTJD' : 'BKJD'}, BJD − ${preprocessing.bjd_ref ?? (preprocessing.mission === 'TESS' ? 2457000 : 2454833)} d)`,
              standoff: 10,
            },
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          yaxis: {
            title: { text: yTitle, standoff: 10 },
            gridcolor: plotlyTheme.gridColor,
            zerolinecolor: plotlyTheme.zeroColor,
          },
          hovermode: 'closest',
        },
        {
          responsive: true,
          displaylogo: false,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        },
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
  }, [preprocessing, viewMode, transitTimes, plotlyTheme]);

  return (
    <ChartCard
      title={`Interactive Light Curve (${preprocessing.target_name} · ${preprocessing.mission === 'TESS' ? 'Sector ' : 'Quarter '}${preprocessing.quarter_or_sector ?? '—'})`}
      subtitle="Observed spacecraft brightness over time after quality masking & continuum detrending"
      badgeText={`${preprocessing.processed_time.length.toLocaleString()} cadences`}
      controls={controls}
      guide={{
        plainEnglish:
          'A light curve tracks how bright a star appears at regular time intervals. When an orbiting planet crosses in front of the star, it blocks a tiny fraction of starlight, creating brief repeating downward dips.',
        howToRead:
          'Time runs left to right in spacecraft days; relative brightness is normalized around 1.0 (baseline). Triangle markers along the bottom show where the Box Least Squares (BLS) period matches repeating transit midpoints.',
        observationVsModel:
          'Circular points are measured NASA spacecraft flux values. The solid amber line (in Pre-Detrend view) and triangle epochs are algorithmic BLS/continuum fits—not direct confirmation of planets.',
        technicalNote:
          'Slow stellar rotation spots & instrumental thermal drifts are removed using gap-aware iterative Savitzky-Golay / median filtering with transit-dip protection.',
      }}
      footer={
        <>
          <span className="font-mono-tabular">
            {preprocessing.processed_time.length.toLocaleString()} plotted cadences ·{' '}
            {transitTimes.length} BLS predicted transit epochs in span
          </span>
          <span>NASA PDCSAP / SAP · WebGL scattergl</span>
        </>
      }
    >
      <div ref={elRef} className="h-[340px] w-full cursor-crosshair" />
    </ChartCard>
  );
}
