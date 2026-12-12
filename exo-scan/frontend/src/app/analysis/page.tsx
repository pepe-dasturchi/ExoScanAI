"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { runDetectionAnalysis, type DetectionAnalysisPayload } from "@/lib/api";

export default function AnalysisPage() {
  const [targetId, setTargetId] = useState("Kepler-10");
  const [detrendMethod, setDetrendMethod] = useState("savgol");
  const [windowCadences, setWindowCadences] = useState(101);
  const [payload, setPayload] = useState<DetectionAnalysisPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [stage, setStage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const lcRef = useRef<HTMLDivElement | null>(null);
  const blsRef = useRef<HTMLDivElement | null>(null);
  const foldRef = useRef<HTMLDivElement | null>(null);

  async function handleRun(e: FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setStage("Queued");
    try {
      const res = await runDetectionAnalysis(
        {
          target_id: targetId.trim(),
          detrend_method: detrendMethod,
          detrend_window_cadences: windowCadences,
          run_bls_search: true,
        },
        setStage,
      );
      setPayload(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Signal analysis failed");
    } finally {
      setLoading(false);
      setStage(null);
    }
  }

  useEffect(() => {
    if (!payload) return;
    const prep = payload.preprocessing;
    const ti = prep.transit_inspection;
    void import("plotly.js-dist-min").then((mod) => {
      const Plotly = (mod as unknown as { default?: typeof import("plotly.js-dist-min") }).default ?? mod;
      if (lcRef.current) {
        void Plotly.react(
          lcRef.current,
          [
            {
              x: prep.processed_time,
              y: prep.processed_flux,
              type: "scattergl",
              mode: "markers",
              marker: { size: 3.5, color: "#06B6D4" },
              name: "Detrended Flux",
            },
          ],
          {
            paper_bgcolor: "#0C111B",
            plot_bgcolor: "#07090E",
            font: { color: "#CBD5E1", family: "monospace", size: 11 },
            margin: { t: 24, r: 16, b: 44, l: 64 },
            xaxis: { title: { text: "BJD" }, gridcolor: "#1E293B" },
            yaxis: { title: { text: "Relative Flux" }, gridcolor: "#1E293B" },
          },
          { responsive: true, displaylogo: false },
        );
      }
      if (blsRef.current && ti?.bls_periodogram) {
        void Plotly.react(
          blsRef.current,
          [
            {
              x: ti.bls_periodogram.periods_days,
              y: ti.bls_periodogram.power,
              type: "scatter",
              mode: "lines",
              line: { color: "#06B6D4", width: 1.8 },
              name: "BLS Power",
            },
          ],
          {
            paper_bgcolor: "#0C111B",
            plot_bgcolor: "#07090E",
            font: { color: "#CBD5E1", family: "monospace", size: 11 },
            margin: { t: 24, r: 16, b: 44, l: 64 },
            xaxis: { title: { text: "Period (d)" }, gridcolor: "#1E293B" },
            yaxis: { title: { text: "BLS Power" }, gridcolor: "#1E293B" },
          },
          { responsive: true, displaylogo: false },
        );
      }
      if (foldRef.current && prep.phase_folded) {
        void Plotly.react(
          foldRef.current,
          [
            {
              x: prep.phase_folded.phase,
              y: prep.phase_folded.flux,
              type: "scattergl",
              mode: "markers",
              marker: { size: 3, color: "rgba(148,163,184,0.4)" },
              name: "Cadences",
            },
            {
              x: prep.phase_folded.bin_centers,
              y: prep.phase_folded.bin_median_flux,
              type: "scatter",
              mode: "lines+markers",
              line: { color: "#F59E0B", width: 2 },
              name: "Binned Median",
            },
          ],
          {
            paper_bgcolor: "#0C111B",
            plot_bgcolor: "#07090E",
            font: { color: "#CBD5E1", family: "monospace", size: 11 },
            margin: { t: 24, r: 16, b: 44, l: 64 },
            xaxis: { title: { text: "Orbital Phase" }, gridcolor: "#1E293B" },
            yaxis: { title: { text: "Flux" }, gridcolor: "#1E293B" },
          },
          { responsive: true, displaylogo: false },
        );
      }
    });
  }, [payload]);

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-800 pb-6 space-y-2">
        <div className="text-xs text-cyan-300">● Real NASA Observation · Photometric Pipeline &amp; BLS</div>
        <h1 className="font-display text-3xl font-bold text-slate-100">03. Signal Analysis</h1>
      </div>

      <form onSubmit={handleRun} className="observatory-panel flex flex-wrap items-end gap-4 p-4 text-xs">
        <div className="space-y-1">
          <label htmlFor="next-target" className="block text-slate-300">Target</label>
          <input
            id="next-target"
            value={targetId}
            onChange={(e) => setTargetId(e.target.value)}
            className="border border-slate-700 bg-[#07090E] px-3 py-2 font-mono-tabular text-slate-100"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor="next-detrend" className="block text-slate-300">Detrending</label>
          <select
            id="next-detrend"
            value={detrendMethod}
            onChange={(e) => setDetrendMethod(e.target.value)}
            className="border border-slate-700 bg-[#07090E] px-3 py-2 text-slate-100"
          >
            <option value="savgol">Savitzky-Golay</option>
            <option value="running_median">Running Median</option>
          </select>
        </div>
        <div className="space-y-1">
          <label htmlFor="next-window" className="block text-slate-300">Window ({windowCadences})</label>
          <input
            id="next-window"
            type="range"
            min={31}
            max={201}
            step={10}
            value={windowCadences}
            onChange={(e) => setWindowCadences(Number(e.target.value))}
          />
        </div>
        <button
          type="submit"
          disabled={loading}
          className="bg-cyan-500 px-4 py-2 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
        >
          {loading ? `Running (${stage ?? "..."})` : "Run Detection"}
        </button>
      </form>

      {error && <div role="alert" className="border border-rose-500/40 bg-rose-950/20 px-4 py-3 text-xs text-rose-200">{error}</div>}

      {payload && (
        <div className="space-y-6">
          <div className="observatory-panel p-4">
            <div ref={lcRef} className="h-[320px] w-full" />
          </div>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="observatory-panel p-4"><div ref={blsRef} className="h-[280px] w-full" /></div>
            <div className="observatory-panel p-4"><div ref={foldRef} className="h-[280px] w-full" /></div>
          </div>
        </div>
      )}
    </div>
  );
}
