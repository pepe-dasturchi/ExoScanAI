"use client";

import { useEffect, useState } from "react";
import { Download, Search } from "lucide-react";
import LightCurvePlot from "@/components/LightCurvePlot";
import {
  downloadObservation,
  getSeedTargets,
  listObservations,
  type LightCurveData,
  type ProductFile,
  type SeedTarget,
  type TargetResolution,
} from "@/lib/api";

export default function TargetExplorer() {
  const [seeds, setSeeds] = useState<SeedTarget[]>([]);
  const [query, setQuery] = useState("Kepler-10");
  const [target, setTarget] = useState<TargetResolution | null>(null);
  const [products, setProducts] = useState<ProductFile[]>([]);
  const [lightcurve, setLightcurve] = useState<LightCurveData | null>(null);
  const [fluxChannel, setFluxChannel] = useState<"pdcsap" | "sap">("pdcsap");
  const [normalize, setNormalize] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void getSeedTargets().then(setSeeds).catch(() => {});
  }, []);

  async function handleSearch(identifier: string) {
    setLoading(true);
    setError(null);
    try {
      const res = await listObservations(identifier);
      setTarget(res.target);
      setProducts(res.products);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to query NASA MAST");
    } finally {
      setLoading(false);
    }
  }

  async function handleDownload(filename?: string) {
    setLoading(true);
    setError(null);
    try {
      const res = await downloadObservation(target?.canonical_name ?? query, filename);
      setTarget(res.target);
      if (res.lightcurve) {
        setLightcurve(res.lightcurve);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to download FITS product");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-800 pb-6 space-y-2">
        <div className="text-xs text-cyan-300">● Real NASA Archive Query · MAST CAOM &amp; TAP</div>
        <h1 className="font-display text-3xl font-bold text-slate-100">02. Target Explorer</h1>
        <p className="max-w-2xl text-sm text-slate-400">
          Resolve astronomical coordinates, starter Kepler holdings, and FITS light curve products.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <aside className="space-y-6 border border-slate-800 bg-[#0F141F] p-5 lg:col-span-4">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSearch(query);
            }}
            className="space-y-3"
          >
            <label htmlFor="target-input" className="block text-xs font-medium text-slate-400">
              Astronomical Target Identifier
            </label>
            <div className="flex gap-2">
              <input
                id="target-input"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Kepler-10 or KIC 11904151"
                className="w-full border border-slate-700 bg-[#07090E] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={loading}
                className="flex items-center gap-1.5 border border-cyan-500/40 bg-cyan-500/10 px-3 py-2 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20"
              >
                <Search className="h-3.5 w-3.5" />
                Search
              </button>
            </div>
          </form>

          <div className="space-y-2 border-t border-slate-800 pt-4">
            <h2 className="text-xs font-medium text-slate-400">Starter Kepler Targets</h2>
            <div className="space-y-1.5">
              {seeds.map((seed) => (
                <button
                  key={seed.kic_id}
                  type="button"
                  onClick={() => {
                    setQuery(seed.identifier);
                    void handleSearch(seed.identifier);
                  }}
                  className="flex w-full items-center justify-between border border-slate-800 bg-[#07090E] px-3 py-2 text-left text-xs hover:border-slate-600"
                >
                  <span className="font-medium text-slate-200">{seed.identifier}</span>
                  <span className="font-mono-tabular text-slate-400">KIC {seed.kic_id}</span>
                </button>
              ))}
            </div>
          </div>
        </aside>

        <section className="space-y-6 lg:col-span-8">
          {error && (
            <div className="border border-rose-500/40 bg-rose-950/30 px-4 py-3 text-sm text-rose-200">
              {error}
            </div>
          )}

          {target && (
            <div className="border border-slate-800 bg-[#0F141F] p-5">
              <div className="flex flex-wrap items-baseline justify-between gap-4">
                <div>
                  <h2 className="font-display text-2xl font-bold text-slate-100">
                    {target.canonical_name}
                  </h2>
                  <p className="mt-1 text-xs text-slate-400">
                    KIC {target.kic_id ?? "N/A"} · RA {target.ra_deg?.toFixed(5) ?? "—"}° · Dec{" "}
                    {target.dec_deg?.toFixed(5) ?? "—"}°
                  </p>
                </div>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void handleDownload()}
                  className="flex items-center gap-2 bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download First Quarter
                </button>
              </div>
            </div>
          )}

          {lightcurve && (
            <div id="lightcurve" className="border border-slate-800 bg-[#0F141F] p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="font-display text-base font-semibold text-slate-100">
                    {lightcurve.filename}
                  </h2>
                  <p className="text-xs text-slate-400">
                    {lightcurve.valid_cadences} valid cadences · {lightcurve.missing_cadences} masked
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setFluxChannel("pdcsap")}
                    className={`px-3 py-1.5 text-xs ${
                      fluxChannel === "pdcsap"
                        ? "bg-cyan-500 text-slate-950 font-semibold"
                        : "border border-slate-700 text-slate-300"
                    }`}
                  >
                    PDCSAP
                  </button>
                  <button
                    type="button"
                    onClick={() => setFluxChannel("sap")}
                    className={`px-3 py-1.5 text-xs ${
                      fluxChannel === "sap"
                        ? "bg-cyan-500 text-slate-950 font-semibold"
                        : "border border-slate-700 text-slate-300"
                    }`}
                  >
                    SAP
                  </button>
                  <button
                    type="button"
                    onClick={() => setNormalize((v) => !v)}
                    className="border border-slate-700 px-3 py-1.5 text-xs text-slate-300"
                  >
                    {normalize ? "Normalized" : "Raw Flux"}
                  </button>
                </div>
              </div>
              <LightCurvePlot
                lightcurve={lightcurve}
                fluxChannel={fluxChannel}
                normalize={normalize}
              />
            </div>
          )}

          {products.length > 0 && (
            <div id="observations" className="border border-slate-800 bg-[#0F141F] p-5">
              <h2 className="mb-3 font-display text-base font-semibold text-slate-100">
                Available MAST FITS Products ({products.length})
              </h2>
              <div className="divide-y divide-slate-800">
                {products.slice(0, 12).map((p) => (
                  <div key={p.filename} className="flex items-center justify-between py-2.5 text-xs">
                    <div className="min-w-0">
                      <div className="truncate font-mono-tabular text-slate-200">{p.filename}</div>
                      <div className="text-slate-400">
                        {p.mission} · {p.cadence_type} · {(p.size_bytes / 1024).toFixed(1)} KB
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => void handleDownload(p.filename)}
                      className="border border-slate-700 px-3 py-1.5 text-xs text-cyan-300 hover:border-cyan-500"
                    >
                      Load
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
