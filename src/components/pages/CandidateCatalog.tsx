import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, ArrowUpDown, Cpu, Search } from 'lucide-react';
import { fetchCandidates } from '../../lib/api';
import type { KoiCandidateEntry } from '../../types/exoscan';
import { EmptyState, ErrorBanner, LoadingState } from '../ui/DataStates';

type DispositionFilter = 'ALL' | 'CANDIDATE' | 'CONFIRMED' | 'FALSE POSITIVE';
type SortField = 'kepoi_name' | 'koi_period' | 'koi_depth' | 'koi_model_snr' | 'koi_impact';

interface CandidateCatalogProps {
  onScoreKepoi: (kepoiName: string) => void;
  onInspectHost: (kicId: number, periodDays?: number | null) => void;
}

export default function CandidateCatalog({
  onScoreKepoi,
  onInspectHost,
}: CandidateCatalogProps) {
  const [disposition, setDisposition] = useState<DispositionFilter>('ALL');
  const [minSnr, setMinSnr] = useState<string>('10');
  const [maxPeriod, setMaxPeriod] = useState<string>('');
  const [textFilter, setTextFilter] = useState('');
  const [sortField, setSortField] = useState<SortField>('koi_model_snr');
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [offset, setOffset] = useState(0);
  const limit = 50;

  const [candidates, setCandidates] = useState<KoiCandidateEntry[]>([]);
  const [selectedCandidate, setSelectedCandidate] = useState<KoiCandidateEntry | null>(null);
  const [cached, setCached] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadCatalog = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const parsedSnr = minSnr.trim() !== '' && Number.isFinite(Number(minSnr)) ? Number(minSnr) : null;
      const parsedPeriod =
        maxPeriod.trim() !== '' && Number.isFinite(Number(maxPeriod)) ? Number(maxPeriod) : null;

      const res = await fetchCandidates({
        disposition,
        minSnr: parsedSnr,
        maxPeriod: parsedPeriod,
        limit,
        offset,
      });
      setCandidates(res.candidates);
      setCached(res.cached);
      if (res.candidates.length > 0 && !selectedCandidate) {
        setSelectedCandidate(res.candidates[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to query KOI candidate catalog.');
    } finally {
      setLoading(false);
    }
  }, [disposition, minSnr, maxPeriod, offset, selectedCandidate]);

  useEffect(() => {
    void loadCatalog();
  }, [disposition, offset]);

  const filteredAndSorted = useMemo(() => {
    const q = textFilter.trim().toLowerCase();
    const list = q
      ? candidates.filter(
          (c) =>
            c.kepoi_name.toLowerCase().includes(q) ||
            String(c.kepid).includes(q) ||
            c.koi_disposition.toLowerCase().includes(q),
        )
      : [...candidates];

    list.sort((a, b) => {
      if (sortField === 'kepoi_name') {
        return sortAsc
          ? a.kepoi_name.localeCompare(b.kepoi_name)
          : b.kepoi_name.localeCompare(a.kepoi_name);
      }
      const va = a[sortField] ?? -Infinity;
      const vb = b[sortField] ?? -Infinity;
      return sortAsc ? Number(va) - Number(vb) : Number(vb) - Number(va);
    });
    return list;
  }, [candidates, textFilter, sortField, sortAsc]);

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc((prev) => !prev);
    } else {
      setSortField(field);
      setSortAsc(field === 'kepoi_name');
    }
  };

  return (
    <div className="space-y-6">
      <div className="observatory-panel p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap border border-[var(--exo-border)] bg-[var(--exo-plot-bg)] p-0.5 text-xs">
            {(['ALL', 'CANDIDATE', 'CONFIRMED', 'FALSE POSITIVE'] as DispositionFilter[]).map(
              (disp) => (
                <button
                  key={disp}
                  type="button"
                  onClick={() => {
                    setOffset(0);
                    setDisposition(disp);
                  }}
                  className={`px-3 py-1.5 whitespace-nowrap transition-colors ${
                    disposition === disp
                      ? 'bg-[var(--exo-surface-subtle)] font-semibold text-[var(--exo-accent)]'
                      : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
                  }`}
                >
                  {disp}
                </button>
              ),
            )}
          </div>

          <div className="flex items-center gap-3">
            <span className="font-mono-tabular text-[11px] text-[var(--exo-text-muted)]">
              {cached ? 'TTL Cache Hit' : 'Live NASA TAP'}
            </span>
            <button
              type="button"
              onClick={() => void loadCatalog()}
              disabled={loading}
              className="bg-[var(--exo-accent)] px-4 py-2 text-xs font-semibold text-[var(--exo-accent-fg)] hover:bg-[var(--exo-accent-hover)] disabled:opacity-50 whitespace-nowrap"
            >
              {loading ? 'Querying…' : 'Apply Archive Filters'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
          <div className="space-y-1">
            <label htmlFor="catalog-search" className="block text-[var(--exo-text-secondary)]">
              Filter Loaded Page (KOI / KIC)
            </label>
            <div className="relative">
              <Search
                className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--exo-text-muted)]"
                aria-hidden="true"
              />
              <input
                id="catalog-search"
                type="text"
                value={textFilter}
                onChange={(e) => setTextFilter(e.target.value)}
                placeholder="Search K00072.01 or KIC ID..."
                className="exo-input w-full py-2 pl-8 pr-3 font-mono-tabular"
              />
            </div>
          </div>

          <div className="space-y-1">
            <label htmlFor="min-snr" className="block text-[var(--exo-text-secondary)]">
              Minimum Transit SNR
            </label>
            <input
              id="min-snr"
              type="number"
              step="1"
              value={minSnr}
              onChange={(e) => setMinSnr(e.target.value)}
              className="exo-input w-full px-3 py-2 font-mono-tabular"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="max-period" className="block text-[var(--exo-text-secondary)]">
              Maximum Period (days, optional)
            </label>
            <input
              id="max-period"
              type="number"
              step="1"
              value={maxPeriod}
              onChange={(e) => setMaxPeriod(e.target.value)}
              placeholder="Any period"
              className="exo-input w-full px-3 py-2 font-mono-tabular"
            />
          </div>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => void loadCatalog()} />}
      {loading && (
        <LoadingState
          title="Querying NASA KOI cumulative catalog"
          detail="Fetching Kepler Objects of Interest with physical parameters."
        />
      )}

      {!loading && filteredAndSorted.length === 0 && (
        <EmptyState
          title="No candidates match current filter criteria"
          description="Relax the minimum SNR, maximum period, or text search filter and re-query the archive."
        />
      )}

      {!loading && filteredAndSorted.length > 0 && (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12 items-start">
          <div className="observatory-panel xl:col-span-8 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] text-[var(--exo-text-secondary)]">
                <tr>
                  <th scope="col" className="px-3 py-3 font-medium">
                    <button
                      type="button"
                      onClick={() => toggleSort('kepoi_name')}
                      className="inline-flex items-center gap-1 hover:text-[var(--exo-text)]"
                    >
                      <span>KOI</span>
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col" className="px-3 py-3 font-medium">Disposition</th>
                  <th scope="col" className="px-3 py-3 font-medium text-right">
                    <button
                      type="button"
                      onClick={() => toggleSort('koi_period')}
                      className="inline-flex items-center gap-1 hover:text-[var(--exo-text)]"
                    >
                      <span>Period (d)</span>
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col" className="px-3 py-3 font-medium text-right">
                    <button
                      type="button"
                      onClick={() => toggleSort('koi_depth')}
                      className="inline-flex items-center gap-1 hover:text-[var(--exo-text)]"
                    >
                      <span>Depth (ppm)</span>
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col" className="px-3 py-3 font-medium text-right">
                    <button
                      type="button"
                      onClick={() => toggleSort('koi_model_snr')}
                      className="inline-flex items-center gap-1 hover:text-[var(--exo-text)]"
                    >
                      <span>SNR</span>
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col" className="px-3 py-3 font-medium text-right">
                    <button
                      type="button"
                      onClick={() => toggleSort('koi_impact')}
                      className="inline-flex items-center gap-1 hover:text-[var(--exo-text)]"
                    >
                      <span>Impact b</span>
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--exo-border-subtle)]">
                {filteredAndSorted.map((row) => {
                  const selected = selectedCandidate?.kepoi_name === row.kepoi_name;
                  return (
                    <tr
                      key={row.kepoi_name}
                      onClick={() => setSelectedCandidate(row)}
                      className={`cursor-pointer transition-colors ${
                        selected
                          ? 'bg-[var(--exo-surface-subtle)]'
                          : 'hover:bg-[var(--exo-surface-subtle)]/70'
                      }`}
                    >
                      <td className="px-3 py-2.5">
                        <div className="font-mono-tabular font-medium text-[var(--exo-text)]">
                          {row.kepoi_name}
                        </div>
                        <div className="font-mono-tabular text-[11px] text-[var(--exo-text-muted)]">
                          KIC {row.kepid}
                        </div>
                      </td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`text-xs font-medium ${
                            row.koi_disposition === 'CONFIRMED'
                              ? 'text-emerald-700 dark:text-emerald-300'
                              : row.koi_disposition === 'CANDIDATE'
                                ? 'text-[var(--exo-text)]'
                                : 'text-amber-700 dark:text-amber-300'
                          }`}
                        >
                          {row.koi_disposition}
                        </span>
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text-secondary)]">
                        {row.koi_period !== null ? row.koi_period.toFixed(4) : '—'}
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text-secondary)]">
                        {row.koi_depth !== null ? row.koi_depth.toFixed(0) : '—'}
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text)]">
                        {row.koi_model_snr !== null ? row.koi_model_snr.toFixed(1) : '—'}
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[var(--exo-text-secondary)]">
                        {row.koi_impact !== null ? row.koi_impact.toFixed(3) : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <div className="flex items-center justify-between border-t border-[var(--exo-border)] px-4 py-3 text-xs text-[var(--exo-text-secondary)]">
              <span className="font-mono-tabular">
                Showing {filteredAndSorted.length} rows · Offset {offset}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={offset === 0}
                  onClick={() => setOffset((o) => Math.max(0, o - limit))}
                  className="border border-[var(--exo-border)] px-3 py-1 text-[var(--exo-text)] disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={candidates.length < limit}
                  onClick={() => setOffset((o) => o + limit)}
                  className="border border-[var(--exo-border)] px-3 py-1 text-[var(--exo-text)] disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </div>

          <aside className="observatory-panel xl:col-span-4 p-5 space-y-4">
            {selectedCandidate ? (
              <>
                <div className="border-b border-[var(--exo-border)] pb-3">
                  <div className="font-mono-tabular text-xs text-[var(--exo-text-secondary)]">
                    KIC {selectedCandidate.kepid} · {selectedCandidate.koi_disposition}
                  </div>
                  <h2 className="font-display mt-1 text-xl font-bold text-[var(--exo-text)]">
                    {selectedCandidate.kepoi_name}
                  </h2>
                </div>

                <dl className="grid grid-cols-2 gap-3 text-xs">
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Orbital Period</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_period !== null
                        ? `${selectedCandidate.koi_period.toFixed(6)} d`
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Epoch (BKJD)</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_time0bk !== null
                        ? selectedCandidate.koi_time0bk.toFixed(4)
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Transit Duration</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_duration !== null
                        ? `${selectedCandidate.koi_duration.toFixed(2)} hr`
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Transit Depth</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_depth !== null
                        ? `${selectedCandidate.koi_depth.toFixed(1)} ppm`
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Radius Ratio (Rp/R*)</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_ror !== null
                        ? selectedCandidate.koi_ror.toFixed(4)
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Semi-Major (a/R*)</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_dor !== null
                        ? selectedCandidate.koi_dor.toFixed(2)
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Stellar Teff</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_steff !== null &&
                      selectedCandidate.koi_steff !== undefined
                        ? `${selectedCandidate.koi_steff.toFixed(0)} K`
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--exo-text-muted)]">Kepler Mag</dt>
                    <dd className="font-mono-tabular text-[var(--exo-text)]">
                      {selectedCandidate.koi_kepmag !== null &&
                      selectedCandidate.koi_kepmag !== undefined
                        ? selectedCandidate.koi_kepmag.toFixed(2)
                        : '—'}
                    </dd>
                  </div>
                </dl>

                <div className="space-y-2 border-t border-[var(--exo-border)] pt-4">
                  <button
                    type="button"
                    onClick={() => onScoreKepoi(selectedCandidate.kepoi_name)}
                    className="flex w-full items-center justify-center gap-2 bg-amber-600 px-4 py-2 text-xs font-semibold text-white hover:bg-amber-500 dark:bg-amber-500 dark:text-slate-950 dark:hover:bg-amber-400"
                  >
                    <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Score in Model Evaluation</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onInspectHost(selectedCandidate.kepid, selectedCandidate.koi_period)
                    }
                    className="flex w-full items-center justify-center gap-2 border border-[var(--exo-border)] px-4 py-2 text-xs font-medium text-[var(--exo-text)] hover:border-[var(--exo-accent)]"
                  >
                    <Activity className="h-3.5 w-3.5 text-[var(--exo-accent)]" aria-hidden="true" />
                    <span>Analyze Host KIC {selectedCandidate.kepid} Light Curve</span>
                  </button>
                </div>
              </>
            ) : (
              <div className="text-xs text-[var(--exo-text-secondary)]">
                Select any row from the catalog table to inspect transit and stellar geometry.
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
