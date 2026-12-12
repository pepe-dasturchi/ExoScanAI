import { useEffect, useMemo, useRef } from 'react';
import type { LightCurveData, PlanetSummary } from '../types/exoscan';

interface PlotlyLightCurveProps {
  lightcurve: LightCurveData;
  fluxChannel: 'pdcsap' | 'sap';
  normalize: boolean;
  maskQuality: boolean;
  phaseFoldPlanet: PlanetSummary | null;
}

export default function PlotlyLightCurve({
  lightcurve,
  fluxChannel,
  normalize,
  maskQuality,
  phaseFoldPlanet,
}: PlotlyLightCurveProps) {
  const plotRef = useRef<HTMLDivElement | null>(null);

  const series = useMemo(() => {
    const rawFlux = fluxChannel === 'pdcsap' ? lightcurve.pdcsap_flux : lightcurve.sap_flux;
    const xVals: number[] = [];
    const yRaw: number[] = [];

    for (let i = 0; i < lightcurve.time.length; i += 1) {
      const t = lightcurve.time[i];
      const f = rawFlux[i];
      const q = lightcurve.quality[i] ?? 0;
      if (typeof t !== 'number' || typeof f !== 'number' || !Number.isFinite(f)) continue;
      if (maskQuality && q !== 0) continue;
      xVals.push(t);
      yRaw.push(f);
    }

    let yVals = yRaw;
    let yTitle = `${fluxChannel === 'pdcsap' ? 'PDCSAP Flux' : 'SAP Flux'} (${lightcurve.flux_unit})`;
    if (normalize && yRaw.length > 0) {
      const sorted = [...yRaw].sort((a, b) => a - b);
      const med = sorted[Math.floor(sorted.length / 2)] || 1;
      yVals = yRaw.map((val) => val / med);
      yTitle = 'Normalized Relative Flux';
    }

    let finalX = xVals;
    let xTitle = `Barycentric Julian Date - ${lightcurve.bjd_ref ?? 2454833} (${lightcurve.time_unit})`;
    if (phaseFoldPlanet && phaseFoldPlanet.pl_orbper_days && phaseFoldPlanet.pl_orbper_days > 0) {
      const p = phaseFoldPlanet.pl_orbper_days;
      const t0 = xVals[0] ?? 0;
      finalX = xVals.map((t) => ((((t - t0 + 0.5 * p) % p) + p) % p) / p - 0.5);
      xTitle = `Orbital Phase (P = ${p.toFixed(6)} d · ${phaseFoldPlanet.pl_name})`;
    }

    return { x: finalX, y: yVals, xTitle, yTitle };
  }, [lightcurve, fluxChannel, normalize, maskQuality, phaseFoldPlanet]);

  useEffect(() => {
    let active = true;
    const el = plotRef.current;
    if (!el) return;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active || !plotRef.current) return;
      const Plotly = (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ?? PlotlyModule;
      void Plotly.react(
        plotRef.current,
        [
          {
            x: series.x,
            y: series.y,
            type: 'scattergl',
            mode: 'markers',
            marker: {
              size: 3.5,
              color: phaseFoldPlanet ? '#F59E0B' : '#06B6D4',
              opacity: 0.85,
            },
            hovertemplate: 'X: %{x:.5f}<br>Flux: %{y:.6f}<extra></extra>',
          },
        ],
        {
          paper_bgcolor: '#0F141F',
          plot_bgcolor: '#07090E',
          font: {
            color: '#CBD5E1',
            family: 'IBM Plex Mono, monospace',
            size: 11,
          },
          margin: { t: 20, r: 24, b: 52, l: 72 },
          xaxis: {
            title: { text: series.xTitle, standoff: 10 },
            gridcolor: '#1E293B',
            zerolinecolor: '#334155',
            linecolor: '#334155',
          },
          yaxis: {
            title: { text: series.yTitle, standoff: 10 },
            gridcolor: '#1E293B',
            zerolinecolor: '#334155',
            linecolor: '#334155',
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

    return () => {
      active = false;
    };
  }, [series, phaseFoldPlanet]);

  return (
    <div className="relative w-full border border-slate-800 bg-[#07090E]">
      <div ref={plotRef} className="h-[390px] w-full cursor-crosshair" />
      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 bg-[#0F141F] px-4 py-2 text-xs text-slate-400">
        <span className="font-mono-tabular">
          Plotted Points: {series.x.length.toLocaleString()} / {lightcurve.total_cadences.toLocaleString()}
        </span>
        <span className="font-mono-tabular">
          Parser: {lightcurve.parser_engine} · Quarter/Sector: {lightcurve.quarter_or_sector ?? 'N/A'}
        </span>
      </div>
    </div>
  );
}
