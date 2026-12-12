"use client";

import { useEffect, useState } from "react";
import { getExperiments } from "@/lib/api";

export default function ResearchPage() {
  const [report, setReport] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void getExperiments("latest")
      .then((res) => setReport(res.report))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load experiments"));
  }, []);

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-800 pb-6 space-y-2">
        <div className="text-xs text-amber-300">▲ Experimental Framework · Kepler KOI + MAST</div>
        <h1 className="font-display text-3xl font-bold text-slate-100">06. Research Center</h1>
        <p className="max-w-3xl text-sm text-slate-400">
          Review star-grouped Train/Val/Test splits, labeling policies, leakage exclusions, and known scientific boundaries.
        </p>
      </div>

      {error && (
        <div role="alert" className="border border-rose-500/40 bg-rose-950/20 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {report ? (
        <div className="observatory-panel p-5 space-y-3 text-xs text-slate-300">
          <div className="font-mono-tabular text-cyan-300">
            Active Run: {String(report.run_id ?? "latest")} · Seed: {String(report.seed ?? 42)}
          </div>
          <p>
            Models are grouped strictly by host star KIC identifier to prevent multi-planet leakage,
            exclude CANDIDATE rows from ground truth, and omit disposition leakage columns.
          </p>
          <p className="text-amber-200">
            Scientific Boundary: Tabular and 1D-CNN outputs are uncalibrated ranking indices trained on Kepler
            dispositions only and are not validated for autonomous TESS classification or planet confirmation.
          </p>
        </div>
      ) : (
        <div className="observatory-panel p-5 text-xs text-slate-400">Loading experiment report…</div>
      )}
    </div>
  );
}
