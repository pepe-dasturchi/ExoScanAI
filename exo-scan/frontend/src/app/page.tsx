"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { getCandidates, getHealth, getModels, getSeedTargets, type KoiEntry, type SeedTarget } from "@/lib/api";

export default function OverviewPage() {
  const [health, setHealth] = useState<{ status: string; ml_artifacts_ready: boolean; available_models: string[] } | null>(null);
  const [candidates, setCandidates] = useState<KoiEntry[]>([]);
  const [modelsCount, setModelsCount] = useState(0);
  const [seeds, setSeeds] = useState<SeedTarget[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [h, c, m, s] = await Promise.all([
          getHealth().catch(() => null),
          getCandidates("ALL", null, 50, 0).catch(() => ({ candidates: [] })),
          getModels("latest").catch(() => ({ models: [] })),
          getSeedTargets().catch(() => []),
        ]);
        if (!active) return;
        setHealth(h);
        setCandidates(c.candidates);
        setModelsCount(m.models.length);
        setSeeds(s);
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Failed to load observatory telemetry");
      } finally {
        if (active) setLoading(false);
      }
    }
    void load();
    return () => {
      active = false;
    };
  }, []);

  const confirmedCount = candidates.filter((c) => c.koi_disposition === "CONFIRMED").length;
  const candidateCount = candidates.filter((c) => c.koi_disposition === "CANDIDATE").length;

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-800 pb-6 space-y-2">
        <div className="text-xs text-cyan-300">● Real NASA Observation · NASA MAST CAOM + Kepler KOI</div>
        <h1 className="font-display text-3xl font-bold text-slate-100">01. Observatory Overview</h1>
        <p className="max-w-2xl text-sm text-slate-400">
          Monitor live FastAPI backend status, KOI candidate window counts, and curated Kepler target holdings.
        </p>
      </div>

      {error && (
        <div role="alert" className="border border-rose-500/40 bg-rose-950/20 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="observatory-panel p-6 text-xs text-slate-400">Synchronizing observatory telemetry…</div>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div className="observatory-panel p-4">
            <div className="text-xs text-slate-400">Backend Service</div>
            <div className="font-mono-tabular mt-1 text-2xl font-semibold text-cyan-300">
              {health?.status === "ok" ? "● Nominal" : "Offline"}
            </div>
          </div>
          <div className="observatory-panel p-4">
            <div className="text-xs text-slate-400">Starter Target Holdings</div>
            <div className="font-mono-tabular mt-1 text-2xl font-semibold text-slate-100">{seeds.length}</div>
          </div>
          <div className="observatory-panel p-4">
            <div className="text-xs text-slate-400">KOI Window ({candidates.length})</div>
            <div className="font-mono-tabular mt-1 text-2xl font-semibold text-amber-300">
              {candidateCount} / {confirmedCount}
            </div>
          </div>
          <div className="observatory-panel p-4">
            <div className="text-xs text-slate-400">Trained Models Ready</div>
            <div className="font-mono-tabular mt-1 text-2xl font-semibold text-emerald-300">{modelsCount}</div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Link href="/targets" className="observatory-panel p-4 hover:border-cyan-500/60">
          <div className="text-sm font-semibold text-slate-100">Target Explorer</div>
          <p className="mt-1 text-xs text-slate-400">Resolve Kepler stars and MAST FITS products.</p>
        </Link>
        <Link href="/analysis" className="observatory-panel p-4 hover:border-cyan-500/60">
          <div className="text-sm font-semibold text-slate-100">Signal Analysis</div>
          <p className="mt-1 text-xs text-slate-400">Inspect light curves, BLS spectra, and phase folding.</p>
        </Link>
        <Link href="/ai-lab" className="observatory-panel p-4 hover:border-amber-500/60">
          <div className="text-sm font-semibold text-slate-100">AI Lab</div>
          <p className="mt-1 text-xs text-slate-400">Score KOIs and view feature importances.</p>
        </Link>
      </div>
    </div>
  );
}
