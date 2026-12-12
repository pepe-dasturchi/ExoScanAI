import type { ReactNode } from 'react';
import {
  Activity,
  BookOpen,
  Compass,
  Cpu,
  Home,
  LayoutDashboard,
  Moon,
  Search,
  Sun,
} from 'lucide-react';
import { useTheme } from '../../lib/theme';
import type { HealthStatus } from '../../types/exoscan';

export type ObservatoryPageId =
  | 'welcome'
  | 'overview'
  | 'targets'
  | 'analysis'
  | 'evaluation'
  | 'docs';

export interface NavItem {
  id: ObservatoryPageId;
  label: string;
  shortLabel: string;
  sectionIndex: string;
  description: string;
  icon: typeof LayoutDashboard;
}

export const NAV_ITEMS: NavItem[] = [
  {
    id: 'welcome',
    label: 'Welcome & Tour',
    shortLabel: 'Welcome',
    sectionIndex: '00',
    description: 'Intro & pipeline overview',
    icon: Home,
  },
  {
    id: 'overview',
    label: 'Observatory Overview',
    shortLabel: 'Overview',
    sectionIndex: '01',
    description: 'Holdings & activity log',
    icon: LayoutDashboard,
  },
  {
    id: 'targets',
    label: 'Target & KOI Search',
    shortLabel: 'Targets',
    sectionIndex: '02',
    description: 'NASA MAST & KOI table',
    icon: Search,
  },
  {
    id: 'analysis',
    label: 'Signal Analysis',
    shortLabel: 'Analysis',
    sectionIndex: '03',
    description: 'Light curve, BLS & folding',
    icon: Activity,
  },
  {
    id: 'evaluation',
    label: 'Model Evaluation',
    shortLabel: 'Models',
    sectionIndex: '04',
    description: 'Vetting, calibration & TESS',
    icon: Cpu,
  },
  {
    id: 'docs',
    label: 'Methodology & Limits',
    shortLabel: 'Docs',
    sectionIndex: '05',
    description: 'Policies & verification',
    icon: BookOpen,
  },
];

interface AppShellProps {
  activePage: ObservatoryPageId;
  onSelectPage: (page: ObservatoryPageId) => void;
  activeTargetLabel: string;
  health: HealthStatus | null;
  onPrimaryAnalyze: () => void;
  onStartTour: () => void;
  children: ReactNode;
}

export default function AppShell({
  activePage,
  onSelectPage,
  activeTargetLabel,
  health,
  onPrimaryAnalyze,
  onStartTour,
  children,
}: AppShellProps) {
  const { theme, toggleTheme } = useTheme();
  const showSidebar = activePage !== 'welcome';

  return (
    <div className="observatory-canvas min-h-screen text-[var(--exo-text)] flex flex-col">
      <header
        className="sticky top-0 z-30 border-b border-[var(--exo-border)] backdrop-blur-sm"
        style={{ backgroundColor: 'var(--exo-header-bg)' }}
      >
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6 py-3">
          <a
            href="#welcome"
            onClick={(e) => {
              e.preventDefault();
              onSelectPage('welcome');
            }}
            className="font-display text-lg font-bold tracking-wider text-[var(--exo-text)] whitespace-nowrap shrink-0"
          >
            EXO-SCAN
          </a>

          <nav
            aria-label="Primary observatory navigation"
            className="hidden lg:flex items-center gap-6 text-sm font-medium text-[var(--exo-text-secondary)]"
          >
            {NAV_ITEMS.map((item) => {
              const active = activePage === item.id;
              return (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  aria-current={active ? 'page' : undefined}
                  onClick={(e) => {
                    e.preventDefault();
                    onSelectPage(item.id);
                  }}
                  className={`pb-0.5 transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'border-b-2 border-[var(--exo-accent)] text-[var(--exo-text)]'
                      : 'hover:text-[var(--exo-text)]'
                  }`}
                >
                  {item.shortLabel}
                </a>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 sm:gap-2.5 shrink-0">
            <button
              type="button"
              onClick={onStartTour}
              className="inline-flex items-center gap-1.5 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-3 py-1.5 text-xs font-medium text-[var(--exo-text)] transition-colors hover:border-[var(--exo-accent)] hover:text-[var(--exo-accent)] whitespace-nowrap shrink-0"
            >
              <Compass className="h-3.5 w-3.5 text-[var(--exo-accent)]" aria-hidden="true" />
              <span className="hidden sm:inline">Take a Tour</span>
              <span className="sm:hidden">Tour</span>
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              className="inline-flex items-center gap-1.5 border border-[var(--exo-border)] bg-[var(--exo-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--exo-text)] transition-colors hover:border-[var(--exo-accent)] whitespace-nowrap shrink-0"
            >
              {theme === 'dark' ? (
                <Sun className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-slate-700" aria-hidden="true" />
              )}
              <span className="hidden xl:inline">{theme === 'dark' ? 'Light' : 'Dark'}</span>
            </button>

            <button
              type="button"
              onClick={onPrimaryAnalyze}
              className="bg-[var(--exo-accent)] px-3.5 sm:px-4 py-1.5 text-xs font-semibold text-[var(--exo-accent-fg)] transition-colors hover:bg-[var(--exo-accent-hover)] whitespace-nowrap shrink-0"
            >
              Analyze Target
            </button>
          </div>
        </div>

        <nav
          aria-label="Compact navigation"
          className="flex items-center gap-5 overflow-x-auto border-t border-[var(--exo-border-subtle)] px-4 py-2 lg:hidden"
        >
          {NAV_ITEMS.map((item) => {
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => onSelectPage(item.id)}
                className={`text-xs font-medium whitespace-nowrap shrink-0 pb-0.5 ${
                  active
                    ? 'border-b-2 border-[var(--exo-accent)] text-[var(--exo-accent)]'
                    : 'text-[var(--exo-text-secondary)] hover:text-[var(--exo-text)]'
                }`}
              >
                {item.shortLabel}
              </button>
            );
          })}
        </nav>
      </header>

      <div className="mx-auto flex w-full max-w-[1440px] flex-1">
        {showSidebar && (
          <aside
            aria-label="Observatory module directory"
            className="hidden lg:flex w-64 shrink-0 flex-col justify-between border-r border-[var(--exo-border)] px-4 py-6"
            style={{ backgroundColor: 'var(--exo-sidebar-bg)' }}
          >
            <div>
              <div className="px-2 pb-3 text-xs font-medium text-[var(--exo-text-secondary)]">
                Observatory Modules
              </div>
              <ul className="space-y-1">
                {NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  const active = activePage === item.id;
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        aria-current={active ? 'page' : undefined}
                        onClick={() => onSelectPage(item.id)}
                        className={`flex w-full items-start gap-3 px-3 py-2.5 text-left transition-colors ${
                          active
                            ? 'bg-[var(--exo-surface)] text-[var(--exo-text)] border border-[var(--exo-border)]'
                            : 'border border-transparent text-[var(--exo-text-secondary)] hover:bg-[var(--exo-surface)]/60 hover:text-[var(--exo-text)]'
                        }`}
                      >
                        <Icon
                          className={`mt-0.5 h-4 w-4 shrink-0 ${
                            active ? 'text-[var(--exo-accent)]' : 'text-[var(--exo-text-muted)]'
                          }`}
                          aria-hidden="true"
                        />
                        <span className="min-w-0">
                          <span className="block text-sm font-medium leading-tight whitespace-nowrap truncate">
                            {item.sectionIndex}. {item.label}
                          </span>
                          <span className="mt-0.5 block text-xs text-[var(--exo-text-muted)] truncate">
                            {item.description}
                          </span>
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>

            <div className="mt-8 border-t border-[var(--exo-border)] pt-4 px-2 space-y-2 text-xs text-[var(--exo-text-secondary)]">
              <div>
                <span className="text-[var(--exo-text-muted)]">Active Target:</span>{' '}
                <span className="font-mono-tabular text-[var(--exo-text)]">{activeTargetLabel}</span>
              </div>
              <div>
                <span className="text-[var(--exo-text-muted)]">Backend:</span>{' '}
                {health ? (
                  <span className="font-mono-tabular text-emerald-700 dark:text-emerald-300">
                    ● Nominal ({health.available_models.length} models)
                  </span>
                ) : (
                  <span className="font-mono-tabular text-amber-700 dark:text-amber-300">
                    ▲ Connecting
                  </span>
                )}
              </div>
              <div className="text-[11px] leading-relaxed text-[var(--exo-text-muted)]">
                Data sourced from NASA MAST CAOM &amp; NASA Exoplanet Archive TAP. ML outputs are
                experimental ranking scores, not confirmed detections.
              </div>
            </div>
          </aside>
        )}

        <main className="min-w-0 flex-1 px-4 py-6 sm:px-8 sm:py-8 flex flex-col justify-between gap-8">
          <div>{children}</div>
          <footer className="border-t border-[var(--exo-border)] pt-4 text-[11px] text-[var(--exo-text-muted)] flex flex-wrap items-center justify-between gap-2">
            <span>
              NASA Open Data Attribution: Kepler &amp; TESS time-series photometry via MAST (STScI) and
              KOI/Planetary Systems tables via NASA Exoplanet Archive (Caltech/IPAC).
            </span>
            <button
              type="button"
              onClick={() => onSelectPage('docs')}
              className="text-[var(--exo-accent)] hover:underline whitespace-nowrap"
            >
              Research limitations &amp; methodology
            </button>
          </footer>
        </main>
      </div>
    </div>
  );
}
