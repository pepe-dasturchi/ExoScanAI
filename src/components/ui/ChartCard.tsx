import { useState, type ReactNode } from 'react';
import { ChevronDown, ChevronUp, HelpCircle } from 'lucide-react';

export interface ChartGuide {
  plainEnglish: string;
  howToRead: string;
  observationVsModel?: string;
  technicalNote?: string;
}

interface ChartCardProps {
  title: string;
  subtitle?: string;
  badgeText?: string;
  controls?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  guide?: ChartGuide;
  defaultGuideOpen?: boolean;
}

export default function ChartCard({
  title,
  subtitle,
  badgeText,
  controls,
  children,
  footer,
  guide,
  defaultGuideOpen = false,
}: ChartCardProps) {
  const [guideOpen, setGuideOpen] = useState(defaultGuideOpen);

  return (
    <figure className="observatory-panel w-full overflow-hidden">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--exo-border)] px-4 py-3">
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="font-display text-sm font-semibold text-[var(--exo-text)]">{title}</h3>
            {badgeText && (
              <span className="font-mono-tabular text-[11px] text-[var(--exo-text-secondary)]">
                · {badgeText}
              </span>
            )}
          </div>
          {subtitle && (
            <p className="text-xs text-[var(--exo-text-secondary)]">{subtitle}</p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {controls}
          {guide && (
            <button
              type="button"
              aria-expanded={guideOpen}
              onClick={() => setGuideOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 border border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--exo-text-secondary)] transition-colors hover:border-[var(--exo-accent)] hover:text-[var(--exo-text)] whitespace-nowrap"
            >
              <HelpCircle className="h-3.5 w-3.5 text-[var(--exo-text)]" aria-hidden="true" />
              <span>What am I looking at?</span>
              {guideOpen ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          )}
        </div>
      </div>

      {guide && guideOpen && (
        <div className="border-b border-[var(--exo-border)] bg-[var(--exo-surface-subtle)] px-4 py-3 text-xs leading-relaxed text-[var(--exo-text-secondary)] space-y-2">
          <div>
            <strong className="text-[var(--exo-text)]">Plain-English Meaning: </strong>
            <span>{guide.plainEnglish}</span>
          </div>
          <div>
            <strong className="text-[var(--exo-text)]">How to Read This Plot: </strong>
            <span>{guide.howToRead}</span>
          </div>
          {guide.observationVsModel && (
            <div>
              <strong className="text-amber-700 dark:text-amber-300">Observed Data vs. Model Fit: </strong>
              <span>{guide.observationVsModel}</span>
            </div>
          )}
          {guide.technicalNote && (
            <div className="font-mono-tabular text-[11px] text-[var(--exo-text-muted)]">
              Technical Note: {guide.technicalNote}
            </div>
          )}
        </div>
      )}

      <div className="w-full">{children}</div>

      {footer && (
        <figcaption className="flex flex-wrap items-center justify-between gap-4 border-t border-[var(--exo-border)] px-4 py-2 text-xs text-[var(--exo-text-secondary)]">
          {footer}
        </figcaption>
      )}
    </figure>
  );
}
