"use client";

import { useEffect, useState } from "react";
import { getCandidates, type KoiEntry } from "@/lib/api";

export default function CandidatesPage() {
  const [disposition, setDisposition] = useState("ALL");
  const [rows, setRows] = useState<KoiEntry[]>([]);
  const [selected, setSelected] = useState<KoiEntry | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    void getCandidates(disposition, 10, 50, 0)
      .then((res) => {
        if (!active) return;
        setRows(res.candidates);
        setSelected(res.candidates[0] ?? null);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load candidates");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [disposition]);

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-800 pb-6 space-y-2">
        <div className="text-xs text-emerald-300">◆ NASA Archive Catalog · Kepler Cumulative KOI Table</div>
        <h1 className="font-display text-3xl font-bold text-slate-100">05. Candidate Catalog</h1>
      </div>

      <div className="flex flex-wrap gap-1 border border-slate-700 bg-[#090D16] p-1 w-fit text-xs">
        {["ALL", "CANDIDATE", "CONFIRMED", "FALSE POSITIVE"].map((d) => (
          <button
            key={d}
            type="button"
            onClick={() => setDisposition(d)}
            className={`px-3 py-1.5 ${disposition === d ? "bg-slate-800 text-cyan-300 font-semibold" : "text-slate-400"}`}
          >
            {d}
          </button>
        ))}
      </div>

      {error && <div role="alert" className="border border-rose-500/40 bg-rose-950/20 px-4 py-3 text-xs text-rose-200">{error}</div>}
      {loading && <div className="observatory-panel p-6 text-xs text-slate-400">Loading KOI candidates…</div>}

      {!loading && rows.length > 0 && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="observatory-panel lg:col-span-8 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-[#090D16] text-slate-400">
                <tr>
                  <th className="px-3 py-2.5">KOI</th>
                  <th className="px-3 py-2.5">Disposition</th>
                  <th className="px-3 py-2.5 text-right">Period (d)</th>
                  <th className="px-3 py-2.5 text-right">Depth (ppm)</th>
                  <th className="px-3 py-2.5 text-right">SNR</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {rows.map((r) => (
                  <tr
                    key={r.kepoi_name}
                    onClick={() => setSelected(r)}
                    className={`cursor-pointer ${selected?.kepoi_name === r.kepoi_name ? "bg-slate-800/60" : "hover:bg-slate-900/40"}`}
                  >
                    <td className="font-mono-tabular px-3 py-2 text-slate-100">{r.kepoi_name}</td>
                    <td className="px-3 py-2 text-slate-300">{r.koi_disposition}</td>
                    <td className="font-mono-tabular px-3 py-2 text-right text-slate-300">{r.koi_period?.toFixed(3) ?? "—"}</td>
                    <td className="font-mono-tabular px-3 py-2 text-right text-slate-300">{r.koi_depth?.toFixed(0) ?? "—"}</td>
                    <td className="font-mono-tabular px-3 py-2 text-right text-slate-200">{r.koi_model_snr?.toFixed(1) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <aside className="observatory-panel lg:col-span-4 p-4 text-xs space-y-2">
            {selected && (
              <>
                <div className="text-base font-bold text-slate-100">{selected.kepoi_name}</div>
                <div className="font-mono-tabular text-slate-400">KIC {selected.kepid} · {selected.koi_disposition}</div>
                <div className="font-mono-tabular pt-2 text-slate-300">Period: {selected.koi_period ?? "—"} d</div>
                <div className="font-mono-tabular text-slate-300">Depth: {selected.koi_depth ?? "—"} ppm</div>
                <div className="font-mono-tabular text-slate-300">Impact b: {selected.koi_impact ?? "—"}</div>
              </>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
