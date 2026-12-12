"use client";

import { useEffect, useRef } from "react";
import type { LightCurveData } from "@/lib/api";

interface LightCurvePlotProps {
  lightcurve: LightCurveData;
  fluxChannel: "pdcsap" | "sap";
  normalize: boolean;
}

export default function LightCurvePlot({
  lightcurve,
  fluxChannel,
  normalize,
}: LightCurvePlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    const el = containerRef.current;
    if (!el) return;

    const rawFlux = fluxChannel === "pdcsap" ? lightcurve.pdcsap_flux : lightcurve.sap_flux;
    const times: number[] = [];
    const values: number[] = [];

    for (let i = 0; i < lightcurve.time.length; i += 1) {
      const f = rawFlux[i];
      if (typeof f === "number" && Number.isFinite(f)) {
        times.push(lightcurve.time[i]);
        values.push(f);
      }
    }

    let yValues = values;
    let yLabel = `Flux (${lightcurve.flux_unit})`;
    if (normalize && values.length > 0) {
      const sorted = [...values].sort((a, b) => a - b);
      const med = sorted[Math.floor(sorted.length / 2)] || 1;
      yValues = values.map((v) => v / med);
      yLabel = "Normalized Relative Flux";
    }

    void import("plotly.js-dist-min").then((PlotlyModule) => {
      if (!active || !containerRef.current) return;
      const Plotly = PlotlyModule.default ?? PlotlyModule;
      void Plotly.react(
        containerRef.current,
        [
          {
            x: times,
            y: yValues,
            type: "scattergl",
            mode: "markers",
            marker: {
              size: 3.5,
              color: "#06B6D4",
              opacity: 0.85,
            },
            name: fluxChannel === "pdcsap" ? "PDCSAP_FLUX" : "SAP_FLUX",
          },
        ],
        {
          paper_bgcolor: "#0F141F",
          plot_bgcolor: "#07090E",
          font: { color: "#CBD5E1", family: "IBM Plex Mono, monospace", size: 11 },
          margin: { t: 24, r: 20, b: 48, l: 68 },
          xaxis: {
            title: { text: `Time (BKJD / BTJD ${lightcurve.time_unit})` },
            gridcolor: "#1E293B",
            zerolinecolor: "#334155",
          },
          yaxis: {
            title: { text: yLabel },
            gridcolor: "#1E293B",
            zerolinecolor: "#334155",
          },
          hovermode: "closest",
        },
        { responsive: true, displaylogo: false },
      );
    });

    return () => {
      active = false;
    };
  }, [lightcurve, fluxChannel, normalize]);

  return <div ref={containerRef} className="h-[380px] w-full cursor-crosshair" />;
}
