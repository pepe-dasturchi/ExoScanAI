import { useMemo } from 'react';
import { Activity, ArrowRight, Compass, Cpu, RefreshCw } from 'lucide-react';
import type {
  ActivityEvent,
  HealthStatus,
  KoiCandidateEntry,
  ModelArtifactSummary,
  ProvenanceRecord,
  SeedTarget,
} from '../../types/exoscan';
import { EmptyState, ErrorBanner, LoadingState, MetricTile, ProvenanceStrip } from '../ui/DataStates';

interface OverviewDashboardProps {
  health: HealthStatus | null;
  cachedObservations: ProvenanceRecord[];
  candidates: KoiCandidateEntry[];
  models: ModelArtifactSummary[];
  seeds: SeedTarget[];
  activityLog: ActivityEvent[];
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  onNavigate: (page: 'overview' | 'targets' | 'analysis' | 'evaluation' | 'docs') => void;
  onInspectTarget: (targetId: string, page?: 'targets' | 'analysis') => void;
}

export default function OverviewDashboard({
  health,
  cachedObservations,
  candidates,
  models,
  seeds,
  activityLog,
  loading,
  error,
  onRefresh,
  onNavigate,
  onInspectTarget,
}: OverviewDashboardProps) {
  const stats = useMemo(() => {
    const uniqueStars = new Set(
      cachedObservations.map((c) => c.canonical_name || String(c.kic_id ?? c.filename)),
    );
    const totalCadences = cachedObservations.reduce(
      (sum, item) => sum + (item.valid_cadences || 0),
      0,
    );
    const confirmedCount = candidates.filter((c) => c.koi_disposition === 'CONFIRMED').length;
    const candidateCount = candidates.filter((c) => c.koi_disposition === 'CANDIDATE').length;
    const fpCount = candidates.filter((c) => c.koi_disposition === 'FALSE POSITIVE').length;
    const readyModels = models.filter((m) => m.ready_for_inference).length;

    return {
      observationCount: cachedObservations.length,
      analyzedStars: uniqueStars.size,
      totalCadences,
      confirmedCount,
      candidateCount,
      fpCount,
      readyModels,
    };
  }, [cachedObservations, candidates, models]);

  const recentCacheItems = useMemo(
    () =>
      [...cachedObservations]
        .sort((a, b) => b.downloaded_at_utc.localeCompare(a.downloaded_at_utc))
        .slice(0, 8),
    [cachedObservations],
  );

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-6 border-b border-[var(--exo-border)] pb-6">
        <div className="max-w-2xl space-y-2">
          <ProvenanceStrip
            sourceType="Real NASA Observation"
            sourceDetail="NASA MAST CAOM + Kepler Cumulative KOI"
            extra="Live scientific backend"
          />
          <h1 className="font-display text-3xl font-bold tracking-tight text-[var(--exo-text)] [text-wrap:balance]">
            Observatory Overview
          </h1>
          <p className="text-sm leading-relaxed text-[var(--exo-text-secondary)]">
            Monitor cached Kepler &amp; TESS light-curve holdings, live NASA Exoplanet Archive candidate
            counts, and saved ML model artifacts across your active research session.
          </p>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="flex items-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-4 py-2 text-xs font-medium text-[var(--exo-text)] transition-colors hover:border-[var(--exo-accent)] hover:text-[var(--exo-accent)] disabled:opacity-50 whitespace-nowrap shrink-0"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          <span>Refresh Holdings</span>
        </button>
      </div>

      {error && <ErrorBanner message={error} onRetry={onRefresh} />}
      {loading && cachedObservations.length === 0 && (
        <LoadingState
          title="Synchronizing observatory holdings"
          detail="Querying local FITS cache, KOI candidate table, and ML artifact registry."
        />
      )}

      <section aria-label="Observatory observation metrics">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <MetricTile
            label="Cached FITS Observations"
            value={String(stats.observationCount)}
            unit="files"
            delta={`${stats.totalCadences.toLocaleString()} valid cadences`}
            tone="cyan"
          />
          <MetricTile
            label="Analyzed Host Targets"
            value={String(stats.analyzedStars)}
            unit="stars"
            delta={`${seeds.length} curated starter presets`}
            tone="neutral"
          />
          <MetricTile
            label="KOI Sample Window"
            value={String(candidates.length)}
            unit="KOIs"
            delta={`${stats.candidateCount} Candidate · ${stats.confirmedCount} Confirmed · ${stats.fpCount} FP`}
            tone="amber"
          />
          <MetricTile
            label="Inference Models Ready"
            value={`${stats.readyModels}/${models.length || 4}`}
            unit="artifacts"
            delta={health?.ml_artifacts_ready ? '● Artifacts verified' : '▲ Run training script'}
            tone={health?.ml_artifacts_ready ? 'emerald' : 'amber'}
          />
        </div>
      </section>

      <div className="grid grid-cols-1 gap-8 xl:grid-cols-12 items-start">
        <section className="xl:col-span-7 space-y-4">
          <div className="flex items-center justify-between gap-4">
            <h2 className="font-display text-lg font-semibold text-[var(--exo-text)]">
              Acquired Light-Curve Observations
            </h2>
            <button
              type="button"
              onClick={() => onNavigate('targets')}
              className="flex items-center gap-1.5 text-xs font-medium text-[var(--exo-accent)] hover:underline whitespace-nowrap shrink-0"
            >
              <span>Explore Targets</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>

          {recentCacheItems.length === 0 ? (
            <EmptyState
              title="No local FITS observations cached yet"
              description="Open Target Search or Signal Analysis to download a Kepler light curve directly from NASA MAST."
              action={
                <button
                  type="button"
                  onClick={() => onInspectTarget('Kepler-10', 'analysis')}
                  className="bg-[var(--exo-accent)] px-4 py-2 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)]"
                >
                  Inspect Kepler-10 Light Curve
                </button>
              }
            />
          ) : (
            <div className="observatory-panel overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                  <tr>
                    <th scope="col" className="px-4 py-3 font-medium">Target</th>
                    <th scope="col" className="px-4 py-3 font-medium">FITS Product</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">Sector / Q</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">Cadences</th>
                    <th scope="col" className="px-4 py-3 font-medium text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                  {recentCacheItems.map((item) => (
                    <tr key={`${item.obs_id}-${item.filename}`} className="hover:bg-[var(--exo-surface-subtle)]">
                      <td className="px-4 py-3 font-medium text-[var(--exo-text)]">
                        <div>{item.canonical_name}</div>
                        <div className="font-mono-tabular text-[11px] text-[var(--exo-text-muted)]">
                          {item.kic_id ? `KIC ${item.kic_id}` : item.tic_id ? `TIC ${item.tic_id}` : '—'} ·{' '}
                          {item.mission}
                        </div>
                      </td>
                      <td className="font-mono-tabular px-4 py-3 text-[var(--exo-text-secondary)]">
                        {item.filename}
                      </td>
                      <td className="font-mono-tabular px-4 py-3 text-right text-[var(--exo-text-secondary)]">
                        {item.quarter_or_sector !== null
                          ? `${item.mission === 'TESS' ? 'S' : 'Q'}${item.quarter_or_sector}`
                          : '—'}
                      </td>
                      <td className="font-mono-tabular px-4 py-3 text-right text-[var(--exo-text)]">
                        {item.valid_cadences.toLocaleString()}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => onInspectTarget(item.canonical_name, 'analysis')}
                          className="text-[var(--exo-accent)] hover:underline whitespace-nowrap"
                        >
                          Analyze
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="xl:col-span-5 space-y-4">
          <h2 className="font-display text-lg font-semibold text-[var(--exo-text)]">
            Recent Observatory Activity
          </h2>

          {activityLog.length === 0 && recentCacheItems.length === 0 ? (
            <EmptyState
              title="No session activity recorded"
              description="Searches, FITS downloads, BLS analyses, and ML predictions executed during your session appear here with provenance."
            />
          ) : (
            <div className="observatory-panel divide-y divide-[var(--exo-border-subtle)]">
              {activityLog.slice(0, 5).map((ev) => (
                <div key={ev.id} className="px-4 py-3 space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-[var(--exo-text)]">{ev.action}</span>
                    <span className="font-mono-tabular text-[var(--exo-text-muted)]">
                      {ev.timestampUtc.slice(11, 19)} UTC
                    </span>
                  </div>
                  <div className="text-xs text-[var(--exo-text-secondary)]">
                    <span className="font-mono-tabular text-[var(--exo-accent)]">{ev.target}</span>
                    <span aria-hidden="true"> · </span>
                    <span>{ev.detail}</span>
                    <span aria-hidden="true"> · </span>
                    <span className="text-[var(--exo-text-muted)]">{ev.sourceKind}</span>
                  </div>
                </div>
              ))}
              {activityLog.length === 0 &&
                recentCacheItems.slice(0, 4).map((item) => (
                  <div key={item.sha256} className="px-4 py-3 space-y-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-medium text-[var(--exo-text)]">FITS Observation Cached</span>
                      <span className="font-mono-tabular text-[var(--exo-text-muted)]">
                        {item.downloaded_at_utc.slice(0, 10)}
                      </span>
                    </div>
                    <div className="text-xs text-[var(--exo-text-secondary)]">
                      <span className="font-mono-tabular text-[var(--exo-accent)]">
                        {item.canonical_name}
                      </span>
                      <span aria-hidden="true"> · </span>
                      <span>{item.filename}</span>
                      <span aria-hidden="true"> · </span>
                      <span className="text-[var(--exo-text-muted)]">NASA MAST CAOM</span>
                    </div>
                  </div>
                ))}
            </div>
          )}

          <div className="observatory-panel-subtle p-4 space-y-3">
            <div className="text-xs font-medium text-[var(--exo-text-secondary)]">
              Direct Observatory Workflows
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <button
                type="button"
                onClick={() => onNavigate('targets')}
                className="flex items-center justify-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3 py-2 text-xs font-medium text-[var(--exo-text)] hover:border-[var(--exo-accent)] whitespace-nowrap"
              >
                <Compass className="h-3.5 w-3.5 text-[var(--exo-accent)]" aria-hidden="true" />
                <span>Target Search</span>
              </button>
              <button
                type="button"
                onClick={() => onNavigate('analysis')}
                className="flex items-center justify-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3 py-2 text-xs font-medium text-[var(--exo-text)] hover:border-[var(--exo-accent)] whitespace-nowrap"
              >
                <Activity className="h-3.5 w-3.5 text-[var(--exo-accent)]" aria-hidden="true" />
                <span>Signal Analysis</span>
              </button>
              <button
                type="button"
                onClick={() => onNavigate('evaluation')}
                className="flex items-center justify-center gap-2 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3 py-2 text-xs font-medium text-[var(--exo-text)] hover:border-[var(--exo-accent)] whitespace-nowrap"
              >
                <Cpu className="h-3.5 w-3.5 text-amber-700 dark:text-amber-400" aria-hidden="true" />
                <span>Models &amp; Triage</span>
              </button>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
