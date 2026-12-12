import { useEffect, useState } from 'react';
import { Compass, Table2 } from 'lucide-react';
import type { SeedTarget, TargetDetailResponse } from '../../types/exoscan';
import { ProvenanceStrip } from '../ui/DataStates';
import CandidateCatalog from './CandidateCatalog';
import TargetExplorer from './TargetExplorer';

export type TargetSearchTab = 'resolver' | 'catalog';

interface TargetSearchPageProps {
  initialTab?: TargetSearchTab;
  seeds: SeedTarget[];
  selectedTargetId: string;
  targetDetail: TargetDetailResponse | null;
  onTargetDetailLoaded: (detail: TargetDetailResponse) => void;
  onLogActivity: (action: string, target: string, detail: string, sourceKind: 'NASA Archive' | 'Local Cache') => void;
  onAnalyzeProduct: (targetId: string, productFilename?: string, periodDays?: number | null) => void;
  onScoreKepoi: (kepoiName: string) => void;
  onInspectHost: (kicId: number, periodDays?: number | null) => void;
}

export default function TargetSearchPage({
  initialTab = 'resolver',
  seeds,
  selectedTargetId,
  targetDetail,
  onTargetDetailLoaded,
  onLogActivity,
  onAnalyzeProduct,
  onScoreKepoi,
  onInspectHost,
}: TargetSearchPageProps) {
  const [activeTab, setActiveTab] = useState<TargetSearchTab>(initialTab);

  useEffect(() => {
    setActiveTab(initialTab);
  }, [initialTab]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--exo-border)] pb-6">
        <div className="space-y-2 max-w-3xl">
          <ProvenanceStrip
            sourceType="NASA Archive Catalog"
            sourceDetail="NASA Exoplanet Archive TAP + STScI MAST CAOM"
            extra="Kepler & TESS registry"
          />
          <h1 className="font-display text-3xl font-bold tracking-tight text-[var(--exo-text)] [text-wrap:balance]">
            Target Search &amp; KOI Catalog
          </h1>
          <p className="text-sm leading-relaxed text-[var(--exo-text-secondary)]">
            Resolve individual host stars and inspect FITS files, or filter all 9,564 Kepler Objects of Interest before launching photometric analysis or ML triage.
          </p>
        </div>

        <div className="flex border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setActiveTab('resolver')}
            className={`inline-flex items-center gap-1.5 px-3.5 py-2 whitespace-nowrap transition-colors ${
              activeTab === 'resolver'
                ? 'bg-[var(--exo-surface)] font-semibold text-[var(--exo-accent)]'
                : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
            }`}
          >
            <Compass className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Star &amp; FITS Resolver</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('catalog')}
            className={`inline-flex items-center gap-1.5 px-3.5 py-2 whitespace-nowrap transition-colors ${
              activeTab === 'catalog'
                ? 'bg-[var(--exo-surface)] font-semibold text-[var(--exo-accent)]'
                : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
            }`}
          >
            <Table2 className="h-3.5 w-3.5" aria-hidden="true" />
            <span>KOI Candidate Table</span>
          </button>
        </div>
      </div>

      {/* Concise disposition glossary */}
      <div className="observatory-panel-subtle grid grid-cols-1 gap-3 px-4 py-3 text-xs md:grid-cols-3">
        <div>
          <strong className="text-emerald-700 dark:text-emerald-300">● CONFIRMED: </strong>
          <span className="text-[var(--exo-text-secondary)]">
            Verified planet (trained positive label 1; 2,746 clean KOIs).
          </span>
        </div>
        <div>
          <strong className="text-amber-700 dark:text-amber-300">▲ FALSE POSITIVE: </strong>
          <span className="text-[var(--exo-text-secondary)]">
            Eclipsing binary, background blend, or instrumental glitch (trained label 0; 4,582 KOIs).
          </span>
        </div>
        <div>
          <strong className="text-[var(--exo-text)]">◆ CANDIDATE: </strong>
          <span className="text-[var(--exo-text-secondary)]">
            Unconfirmed signal (1,977 KOIs excluded from training ground truth).
          </span>
        </div>
      </div>

      {activeTab === 'resolver' ? (
        <TargetExplorer
          seeds={seeds}
          selectedTargetId={selectedTargetId}
          targetDetail={targetDetail}
          onTargetDetailLoaded={onTargetDetailLoaded}
          onLogActivity={onLogActivity}
          onAnalyzeProduct={onAnalyzeProduct}
          onScoreKepoi={onScoreKepoi}
        />
      ) : (
        <CandidateCatalog onScoreKepoi={onScoreKepoi} onInspectHost={onInspectHost} />
      )}
    </div>
  );
}
