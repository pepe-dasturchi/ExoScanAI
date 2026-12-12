import { useState, type FormEvent } from 'react';
import { Activity, Cpu, ExternalLink, Search } from 'lucide-react';
import { fetchTargetDetail, searchTargets } from '../../lib/api';
import type {
  SeedTarget,
  TargetDetailResponse,
  TargetSearchHit,
} from '../../types/exoscan';
import { EmptyState, ErrorBanner, LoadingState, MetricTile } from '../ui/DataStates';

interface TargetExplorerProps {
  seeds: SeedTarget[];
  selectedTargetId: string;
  targetDetail: TargetDetailResponse | null;
  onTargetDetailLoaded: (detail: TargetDetailResponse) => void;
  onLogActivity: (action: string, target: string, detail: string, sourceKind: 'NASA Archive' | 'Local Cache') => void;
  onAnalyzeProduct: (targetId: string, productFilename?: string, periodDays?: number | null) => void;
  onScoreKepoi: (kepoiName: string) => void;
}

export default function TargetExplorer({
  seeds,
  selectedTargetId,
  targetDetail,
  onTargetDetailLoaded,
  onLogActivity,
  onAnalyzeProduct,
  onScoreKepoi,
}: TargetExplorerProps) {
  const [query, setQuery] = useState(selectedTargetId || 'Kepler-10');
  const [searchHits, setSearchHits] = useState<TargetSearchHit[]>([]);
  const [loadingSearch, setLoadingSearch] = useState(false);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDossier = async (identifier: string) => {
    const clean = identifier.trim();
    if (!clean) return;
    setLoadingDetail(true);
    setError(null);
    try {
      const detail = await fetchTargetDetail(clean, true);
      onTargetDetailLoaded(detail);
      onLogActivity(
        'Target Resolved',
        detail.target.canonical_name,
        `${detail.observations.length} MAST observations · ${detail.koi_entries.length} KOIs`,
        detail.cached ? 'Local Cache' : 'NASA Archive',
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to resolve target from NASA archives.');
    } finally {
      setLoadingDetail(false);
    }
  };

  const handleSearch = async (e: FormEvent) => {
    e.preventDefault();
    const clean = query.trim();
    if (!clean) return;
    setLoadingSearch(true);
    setError(null);
    try {
      const res = await searchTargets(clean, 12);
      setSearchHits(res.results);
      if (res.results.length > 0) {
        await loadDossier(res.results[0].canonical_name);
      } else {
        setError(`No NASA Kepler/KOI catalog entries matched "${clean}". Try a Kepler name (e.g. Kepler-10), KIC ID, or KOI.`);
      }
    } catch (err) {
      setSearchHits([]);
      setError(err instanceof Error ? err.message : 'Target search failed.');
    } finally {
      setLoadingSearch(false);
    }
  };

  const tgt = targetDetail?.target ?? null;

  return (
    <div className="space-y-8">
      <div className="observatory-panel p-5 space-y-4">
        <form onSubmit={handleSearch} className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="flex-1 space-y-1.5">
            <label htmlFor="target-search-input" className="block text-xs font-medium text-[var(--exo-text-secondary)]">
              Astronomical Identifier (Kepler name, KIC ID, or KOI)
            </label>
            <div className="relative">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--exo-text-muted)]"
                aria-hidden="true"
              />
              <input
                id="target-search-input"
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. Kepler-10, KIC 11904151, Kepler-11, K00072.01"
                className="exo-input w-full py-2.5 pl-9 pr-3 font-mono-tabular text-sm"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loadingSearch || loadingDetail}
            className="bg-[var(--exo-accent)] px-5 py-2.5 text-xs font-semibold text-[var(--exo-accent-fg)] transition-colors hover:bg-[var(--exo-accent-hover)] disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            {loadingSearch || loadingDetail ? 'Querying NASA…' : 'Search & Resolve'}
          </button>
        </form>

        {seeds.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 pt-1 text-xs">
            <span className="text-[var(--exo-text-secondary)]">Starter targets:</span>
            {seeds.map((seed) => (
              <button
                key={seed.identifier}
                type="button"
                onClick={() => {
                  setQuery(seed.identifier);
                  void loadDossier(seed.identifier);
                }}
                className="border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] px-2.5 py-1 font-mono-tabular text-[var(--exo-text)] transition-colors hover:border-[var(--exo-accent)] hover:text-[var(--exo-accent)] whitespace-nowrap"
              >
                {seed.identifier}
              </button>
            ))}
          </div>
        )}
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {searchHits.length > 1 && (
        <section aria-label="Search results" className="space-y-2">
          <h2 className="text-xs font-medium text-[var(--exo-text-secondary)]">
            Matching Catalog Entries ({searchHits.length})
          </h2>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            {searchHits.slice(0, 6).map((hit) => (
              <button
                key={`${hit.canonical_name}-${hit.kic_id}`}
                type="button"
                onClick={() => {
                  setQuery(hit.canonical_name);
                  void loadDossier(hit.canonical_name);
                }}
                className="observatory-panel-subtle p-3 text-left transition-colors hover:border-[var(--exo-accent)]"
              >
                <div className="font-medium text-sm text-[var(--exo-text)]">{hit.canonical_name}</div>
                <div className="font-mono-tabular mt-1 text-xs text-[var(--exo-text-secondary)]">
                  KIC {hit.kic_id ?? '—'} · {hit.planet_count} planets · {hit.koi_dispositions.join('/') || 'KOI'}
                </div>
              </button>
            ))}
          </div>
        </section>
      )}

      {loadingDetail && (
        <LoadingState
          title={`Retrieving dossier for ${query}`}
          detail="Fetching stellar parameters, KOI rows, and MAST CAOM observation products."
        />
      )}

      {!loadingDetail && !tgt && (
        <EmptyState
          title="No target loaded yet"
          description="Search for any Kepler host star, KIC identifier, or KOI above to retrieve live stellar metadata and observation tables."
        />
      )}

      {!loadingDetail && tgt && targetDetail && (
        <div className="space-y-8">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--exo-border)] pb-4">
            <div>
              <h2 className="font-display text-2xl font-bold text-[var(--exo-text)]">
                {tgt.canonical_name}
              </h2>
              <div className="font-mono-tabular mt-1 text-xs text-[var(--exo-text-secondary)]">
                KIC {tgt.kic_id ?? '—'} · MAST {tgt.mast_target_name ?? '—'} · RA{' '}
                {tgt.ra_deg !== null ? `${tgt.ra_deg.toFixed(4)}°` : '—'} · Dec{' '}
                {tgt.dec_deg !== null ? `${tgt.dec_deg.toFixed(4)}°` : '—'}
              </div>
            </div>

            <button
              type="button"
              onClick={() =>
                onAnalyzeProduct(
                  tgt.canonical_name,
                  targetDetail.products[0]?.filename,
                  tgt.planets[0]?.pl_orbper_days ?? null,
                )
              }
              className="flex items-center gap-2 bg-[var(--exo-accent)] px-4 py-2 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)] whitespace-nowrap shrink-0"
            >
              <Activity className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Open in Signal Analysis</span>
            </button>
          </div>

          <section aria-label="Host star metadata">
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
              <MetricTile
                label="Effective Temperature (Teff)"
                value={tgt.stellar_teff_k !== null ? tgt.stellar_teff_k.toFixed(0) : '—'}
                unit="K"
                tone="amber"
              />
              <MetricTile
                label="Stellar Radius"
                value={tgt.stellar_radius_solar !== null ? tgt.stellar_radius_solar.toFixed(3) : '—'}
                unit="R☉"
                tone="cyan"
              />
              <MetricTile
                label="Stellar Mass"
                value={tgt.stellar_mass_solar !== null ? tgt.stellar_mass_solar.toFixed(3) : '—'}
                unit="M☉"
              />
              <MetricTile
                label="Parallax Distance"
                value={tgt.distance_pc !== null ? tgt.distance_pc.toFixed(1) : '—'}
                unit="pc"
              />
            </div>
          </section>

          <div className="grid grid-cols-1 gap-8 xl:grid-cols-2">
            <section className="space-y-3">
              <h3 className="font-display text-base font-semibold text-[var(--exo-text)]">
                Confirmed Planets ({tgt.planets.length})
              </h3>
              {tgt.planets.length === 0 ? (
                <EmptyState
                  title="No confirmed planets listed"
                  description="Check the KOI table for unconfirmed candidates or false positives associated with this star."
                />
              ) : (
                <div className="observatory-panel overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                      <tr>
                        <th scope="col" className="px-4 py-2.5 font-medium">Planet</th>
                        <th scope="col" className="px-4 py-2.5 font-medium text-right">Period (d)</th>
                        <th scope="col" className="px-4 py-2.5 font-medium text-right">Radius (R⊕)</th>
                        <th scope="col" className="px-4 py-2.5 font-medium text-right">Teq (K)</th>
                        <th scope="col" className="px-4 py-2.5 font-medium text-right">Fold</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                      {tgt.planets.map((pl) => (
                        <tr key={pl.pl_name} className="hover:bg-[var(--exo-surface-subtle)]">
                          <td className="px-4 py-2.5 font-medium text-[var(--exo-text)]">{pl.pl_name}</td>
                          <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                            {pl.pl_orbper_days !== null ? pl.pl_orbper_days.toFixed(5) : '—'}
                          </td>
                          <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                            {pl.pl_rade_earth !== null ? pl.pl_rade_earth.toFixed(2) : '—'}
                          </td>
                          <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                            {pl.pl_eqt_k !== null ? pl.pl_eqt_k.toFixed(0) : '—'}
                          </td>
                          <td className="px-4 py-2.5 text-right">
                            <button
                              type="button"
                              onClick={() =>
                                onAnalyzeProduct(
                                  tgt.canonical_name,
                                  targetDetail.products[0]?.filename,
                                  pl.pl_orbper_days,
                                )
                              }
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

            <section className="space-y-3">
              <h3 className="font-display text-base font-semibold text-[var(--exo-text)]">
                KOI Catalog Entries ({targetDetail.koi_entries.length})
              </h3>
              {targetDetail.koi_entries.length === 0 ? (
                <EmptyState
                  title="No KOI records found"
                  description="This target has no Kepler Object of Interest records in the cumulative table."
                />
              ) : (
                <div className="observatory-panel overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                      <tr>
                        <th scope="col" className="px-4 py-2.5 font-medium">KOI</th>
                        <th scope="col" className="px-4 py-2.5 font-medium">Disposition</th>
                        <th scope="col" className="px-4 py-2.5 font-medium text-right">Depth (ppm)</th>
                        <th scope="col" className="px-4 py-2.5 font-medium text-right">SNR</th>
                        <th scope="col" className="px-4 py-2.5 font-medium text-right">ML Triage</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                      {targetDetail.koi_entries.map((koi) => (
                        <tr key={koi.kepoi_name} className="hover:bg-[var(--exo-surface-subtle)]">
                          <td className="font-mono-tabular px-4 py-2.5 font-medium text-[var(--exo-text)]">
                            {koi.kepoi_name}
                          </td>
                          <td className="px-4 py-2.5 text-[var(--exo-text-secondary)]">{koi.koi_disposition}</td>
                          <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                            {koi.koi_depth !== null ? koi.koi_depth.toFixed(0) : '—'}
                          </td>
                          <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                            {koi.koi_model_snr !== null ? koi.koi_model_snr.toFixed(1) : '—'}
                          </td>
                          <td className="px-4 py-2.5 text-right">
                            <button
                              type="button"
                              onClick={() => onScoreKepoi(koi.kepoi_name)}
                              className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-300 hover:underline whitespace-nowrap"
                            >
                              <Cpu className="h-3 w-3" aria-hidden="true" />
                              <span>Score</span>
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </div>

          <section className="space-y-3">
            <div className="flex items-center justify-between gap-4">
              <h3 className="font-display text-base font-semibold text-[var(--exo-text)]">
                Available MAST Light-Curve FITS Products ({targetDetail.products.length})
              </h3>
              <span className="font-mono-tabular text-xs text-[var(--exo-text-secondary)]">
                {targetDetail.observations.length} archive observations
              </span>
            </div>

            {targetDetail.observations_error && (
              <ErrorBanner
                message={`MAST CAOM observation retrieval failed: ${targetDetail.observations_error}`}
                onRetry={() => void loadDossier(tgt.canonical_name)}
              />
            )}

            {targetDetail.products.length === 0 ? (
              <EmptyState
                title={
                  targetDetail.observations_error
                    ? 'MAST light-curve list unavailable'
                    : 'No downloadable long-cadence FITS files matched'
                }
                description={
                  targetDetail.observations_error
                    ? 'Target catalog metadata loaded above, but the MAST CAOM observation query did not complete. Retry to re-query FITS products.'
                    : 'Large DVT and pixel target files are excluded automatically to protect transfer bandwidth.'
                }
              />
            ) : (
              <div className="observatory-panel overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                    <tr>
                      <th scope="col" className="px-4 py-2.5 font-medium">Filename</th>
                      <th scope="col" className="px-4 py-2.5 font-medium text-right">Quarter</th>
                      <th scope="col" className="px-4 py-2.5 font-medium text-right">Time Span (MJD)</th>
                      <th scope="col" className="px-4 py-2.5 font-medium text-right">Size</th>
                      <th scope="col" className="px-4 py-2.5 font-medium text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                    {targetDetail.products.slice(0, 18).map((prod) => (
                      <tr key={prod.filename} className="hover:bg-[var(--exo-surface-subtle)]">
                        <td className="font-mono-tabular px-4 py-2.5 text-[var(--exo-text)]">
                          {prod.filename}
                        </td>
                        <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                          {prod.quarter_or_sector !== null ? `Q${prod.quarter_or_sector}` : '—'}
                        </td>
                        <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                          {prod.t_min_mjd !== null && prod.t_max_mjd !== null
                            ? `${prod.t_min_mjd.toFixed(1)} – ${prod.t_max_mjd.toFixed(1)}`
                            : '—'}
                        </td>
                        <td className="font-mono-tabular px-4 py-2.5 text-right text-[var(--exo-text-secondary)]">
                          {(prod.size_bytes / 1024).toFixed(0)} KB
                        </td>
                        <td className="px-4 py-2.5 text-right space-x-3 whitespace-nowrap">
                          <button
                            type="button"
                            onClick={() =>
                              onAnalyzeProduct(
                                tgt.canonical_name,
                                prod.filename,
                                tgt.planets[0]?.pl_orbper_days ?? null,
                              )
                            }
                            className="text-[var(--exo-accent)] hover:underline"
                          >
                            Run Analysis
                          </button>
                          <a
                            href={prod.download_url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]"
                          >
                            <span>MAST</span>
                            <ExternalLink className="h-3 w-3" aria-hidden="true" />
                          </a>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
