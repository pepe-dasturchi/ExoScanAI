import { useEffect, useRef } from 'react';
import { useTheme } from '../lib/theme';
import type { PreprocessingResult } from '../types/exoscan';
import ChartCard from './ui/ChartCard';

interface PlotlyBeforeAfterProps {
  result: PreprocessingResult;
}

export default function PlotlyBeforeAfter({ result }: PlotlyBeforeAfterProps) {
  const beforeRef = useRef<HTMLDivElement | null>(null);
  const afterRef = useRef<HTMLDivElement | null>(null);
  const phaseRef = useRef<HTMLDivElement | null>(null);
  const { plotlyTheme } = useTheme();

  useEffect(() => {
    let active = true;

    const validRawX: number[] = [];
    const validRawY: number[] = [];
    const qFlagX: number[] = [];
    const qFlagY: number[] = [];
    const outlierX: number[] = [];
    const outlierY: number[] = [];

    for (let i = 0; i < result.raw_time.length; i += 1) {
      const t = result.raw_time[i];
      const f = result.raw_normalized_flux[i];
      const st = result.raw_status[i];
      if (typeof t !== 'number' || typeof f !== 'number' || !Number.isFinite(f)) continue;
      if (st === 'quality_flagged') {
        qFlagX.push(t);
        qFlagY.push(f);
      } else if (st === 'outlier') {
        outlierX.push(t);
        outlierY.push(f);
      } else if (st === 'valid') {
        validRawX.push(t);
        validRawY.push(f);
      }
    }

    const yUnitLabel =
      result.config.normalization_mode === 'ppm' ? 'Relative Flux (ppm)' : 'Normalized Flux';
    const frameTag = result.mission === 'TESS' ? 'BTJD' : 'BKJD';
    const refBjd = result.bjd_ref ?? (result.mission === 'TESS' ? 2457000 : 2454833);
    const xLabel = `Time (${frameTag}, BJD − ${refBjd} d)`;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active) return;
      const Plotly =
        (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ??
        PlotlyModule;

      if (beforeRef.current) {
        void Plotly.react(
          beforeRef.current,
          [
            {
              x: validRawX,
              y: validRawY,
              type: 'scattergl',
              mode: 'markers',
              name: 'Raw Valid',
              marker: { size: 3.5, color: plotlyTheme.slate, opacity: 0.78 },
            },
            {
              x: result.processed_time,
              y: result.trend_model,
              type: 'scatter',
              mode: 'lines',
              name: 'Continuum Trend (Model)',
              line: { color: plotlyTheme.amber, width: 2 },
            },
            ...(qFlagX.length > 0
              ? [
                  {
                    x: qFlagX,
                    y: qFlagY,
                    type: 'scatter' as const,
                    mode: 'markers' as const,
                    name: 'Quality Flagged',
                    marker: { size: 6, color: plotlyTheme.amber, symbol: 'diamond-open' as const },
                  },
                ]
              : []),
            ...(outlierX.length > 0
              ? [
                  {
                    x: outlierX,
                    y: outlierY,
                    type: 'scatter' as const,
                    mode: 'markers' as const,
                    name: 'Outliers',
                    marker: { size: 7, color: plotlyTheme.rose, symbol: 'x' as const },
                  },
                ]
              : []),
          ],
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 28, r: 20, b: 46, l: 74 },
            legend: { orientation: 'h', y: 1.13, x: 0, font: { size: 10 } },
            xaxis: {
              title: { text: xLabel, standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            yaxis: {
              title: { text: yUnitLabel, standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            hovermode: 'closest',
          },
          { responsive: true, displaylogo: false },
        );
      }

      if (afterRef.current) {
        void Plotly.react(
          afterRef.current,
          [
            {
              x: result.processed_time,
              y: result.processed_flux,
              type: 'scattergl',
              mode: 'markers',
              name: 'Detrended Cleaned Flux',
              marker: { size: 3.5, color: plotlyTheme.cyan, opacity: 0.85 },
            },
          ],
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 20, r: 20, b: 46, l: 74 },
            xaxis: {
              title: { text: xLabel, standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            yaxis: {
              title: { text: yUnitLabel, standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            hovermode: 'closest',
          },
          { responsive: true, displaylogo: false },
        );
      }

      if (phaseRef.current && result.phase_folded) {
        const pf = result.phase_folded;
        void Plotly.react(
          phaseRef.current,
          [
            {
              x: pf.phase,
              y: pf.flux,
              type: 'scattergl',
              mode: 'markers',
              name: 'Unbinned Phase Cadences',
              marker: { size: 3, color: plotlyTheme.blue, opacity: 0.35 },
            },
            {
              x: pf.bin_centers,
              y: pf.bin_median_flux,
              error_y: {
                type: 'data',
                array: pf.bin_std_err,
                visible: true,
                color: plotlyTheme.amber,
                thickness: 1.2,
              },
              type: 'scatter',
              mode: 'lines+markers',
              name: 'Binned Phase Median',
              line: { color: plotlyTheme.amber, width: 2 },
              marker: { size: 4.5, color: plotlyTheme.amber },
            },
          ],
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 28, r: 20, b: 46, l: 74 },
            legend: { orientation: 'h', y: 1.13, x: 0, font: { size: 10 } },
            xaxis: {
              title: { text: `Orbital Phase (P = ${pf.period_days.toFixed(5)} d)`, standoff: 10 },
              range: [-0.5, 0.5],
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            yaxis: {
              title: { text: yUnitLabel, standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            hovermode: 'closest',
          },
          { responsive: true, displaylogo: false },
        );
      }
    });

    const nodes = [beforeRef.current, afterRef.current, phaseRef.current].filter(
      (n): n is HTMLDivElement => Boolean(n),
    );
    const ro = new ResizeObserver(() => {
      void import('plotly.js-dist-min').then((m) => {
        const P = (m as unknown as { default?: typeof import('plotly.js-dist-min') }).default ?? m;
        for (const n of nodes) {
          P.Plots.resize(n);
        }
      });
    });
    for (const n of nodes) ro.observe(n);

    return () => {
      active = false;
      ro.disconnect();
    };
  }, [result, plotlyTheme]);

  const flaggedOutliers =
    result.outlier_report.upper_outliers_flagged + result.outlier_report.lower_outliers_flagged;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <ChartCard
          title="Before: Raw Normalized Flux & Continuum Model"
          subtitle="Raw telemetry showing spacecraft quality flags, flares, and fitted stellar continuum"
          badgeText={`${result.quality_report.quality_flagged_count} quality · ${flaggedOutliers} outliers`}
          guide={{
            plainEnglish:
              'Before searching for planets, astronomers inspect raw spacecraft data for thruster-firing glitches, cosmic rays, and slow brightness waves caused by rotating starspots.',
            howToRead:
              'Grey dots are valid raw points, amber hollow diamonds are bad spacecraft flags, crimson X marks are isolated outlier spikes, and the amber curve estimates stellar variability.',
          }}
        >
          <div ref={beforeRef} className="h-[310px] w-full cursor-crosshair" />
        </ChartCard>

        <ChartCard
          title="After: Detrended & Transit-Preserved Light Curve"
          subtitle="Flattened light curve with coherent downward dips masked from trend distortion"
          badgeText={`MAD ${result.noise_metrics.raw_mad_ppm} → ${result.noise_metrics.processed_mad_ppm} ppm`}
          guide={{
            plainEnglish:
              'Dividing out the slow stellar continuum makes shallow repeating transits stand out clearly on a flat baseline around 1.0.',
            howToRead:
              'Notice how overall scatter drops (lower MAD in parts-per-million) while genuine downward transit dips remain sharp and undistorted.',
          }}
        >
          <div ref={afterRef} className="h-[310px] w-full cursor-crosshair" />
        </ChartCard>
      </div>

      {result.phase_folded && (
        <ChartCard
          title="Phase-Folded Light Curve & Binned Transit Profile"
          subtitle="Full [-0.5, 0.5] orbital phase check showing secondary eclipse & baseline stability"
          badgeText={`P = ${result.phase_folded.period_days.toFixed(6)} d`}
          footer={
            <>
              <span className="font-mono-tabular">
                Epoch T0 = {result.phase_folded.epoch_bjd.toFixed(4)} · Coherent dips protected:{' '}
                {result.outlier_report.coherent_dips_protected}
              </span>
              <span>Full orbital span [-0.5, +0.5]</span>
            </>
          }
        >
          <div ref={phaseRef} className="h-[320px] w-full cursor-crosshair" />
        </ChartCard>
      )}
    </div>
  );
}
