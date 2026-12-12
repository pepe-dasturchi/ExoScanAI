"use client";

import { useEffect, useState, type FormEvent } from "react";
import { getExperiments, getModels, runPrediction } from "@/lib/api";

export default function AiLabPage() {
  const [models, setModels] = useState<Array<{ model_name: string; display_name: string; validation_pr_auc: number | null; operating_threshold: number | null }>>([]);
  const [selectedModel, setSelectedModel] = useState("random_forest");
  const [kepoiName, setKepoiName] = useState("K00072.01");
  const [prediction, setPrediction] = useState<{ ranking_score: number; operating_threshold: number; predicted_label: string; calibration_disclaimer: string } | null>(null);
  const [report, setReport] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void getModels("latest")
      .then((r) => {
        setModels(r.models);
        if (r.models.length > 0 && !r.models.some((m) => m.model_name === selectedModel)) {
          setSelectedModel(r.models[0].model_name);
        }
      })
      .catch((err) => {
        setModels([]);
        setError(err instanceof Error ? err.message : "Failed to load ML model artifacts");
      });
    void getExperiments("latest")
      .then((r) => setReport(r.report))
      .catch(() => setReport(null));
  }, []);

  async function handlePredict(e: FormEvent) {
    e.preventDefault();
    if (models.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res = await runPrediction({
        model_name: selectedModel,
        run_id: "latest",
        kepoi_name: kepoiName.trim().toUpperCase(),
      });
      setPrediction(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-800 pb-6 space-y-2">
        <div className="text-xs text-amber-300">▲ Trained ML Artifact · Uncalibrated Ranking Scores</div>
        <h1 className="font-display text-3xl font-bold text-slate-100">04. AI Lab</h1>
      </div>

      <form onSubmit={handlePredict} className="observatory-panel flex flex-wrap items-end gap-4 p-4 text-xs">
        <div className="space-y-1">
          <label htmlFor="next-model" className="block text-slate-300">Model</label>
          <select
            id="next-model"
            value={models.length > 0 ? selectedModel : ""}
            onChange={(e) => setSelectedModel(e.target.value)}
            disabled={models.length === 0}
            className="border border-slate-700 bg-[#07090E] px-3 py-2 text-slate-100 disabled:opacity-50"
          >
            {models.length > 0
              ? models.map((m) => (
                  <option key={m.model_name} value={m.model_name}>{m.display_name}</option>
                ))
              : <option value="">No trained artifacts available</option>}
          </select>
        </div>
        <div className="space-y-1">
          <label htmlFor="next-koi" className="block text-slate-300">KOI Name</label>
          <input
            id="next-koi"
            value={kepoiName}
            onChange={(e) => setKepoiName(e.target.value)}
            className="border border-slate-700 bg-[#07090E] px-3 py-2 font-mono-tabular text-slate-100"
          />
        </div>
        <button
          type="submit"
          disabled={loading || models.length === 0}
          className="bg-cyan-500 px-4 py-2 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
        >
          {loading ? "Scoring…" : "Score Target"}
        </button>
      </form>

      {error && <div role="alert" className="border border-rose-500/40 bg-rose-950/20 px-4 py-3 text-xs text-rose-200">{error}</div>}

      {prediction && (
        <div className="observatory-panel p-5 space-y-3">
          <div className="text-lg font-bold text-slate-100">{prediction.predicted_label}</div>
          <div className="font-mono-tabular text-2xl text-cyan-300">
            Score: {prediction.ranking_score.toFixed(4)} (threshold {prediction.operating_threshold.toFixed(4)})
          </div>
          <div className="text-xs text-amber-200">{prediction.calibration_disclaimer}</div>
        </div>
      )}

      {report && (
        <div className="observatory-panel p-4 text-xs text-slate-400">
          Loaded benchmark report run <span className="font-mono-tabular text-slate-200">{String(report.run_id ?? "latest")}</span>.
        </div>
      )}
    </div>
  );
}
