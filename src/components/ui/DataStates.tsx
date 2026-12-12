import type { ReactNode } from 'react';
import { AlertTriangle, Inbox, RefreshCw } from 'lucide-react';

export function LoadingState({
  title,
  detail,
  progressPercent,
}: {
  title: string;
  detail?: string;
  progressPercent?: number | null;
}) {
  const hasProgress = typeof progressPercent === 'number' && Number.isFinite(progressPercent);
  const clamped = hasProgress ? Math.min(100, Math.max(0, Math.round(progressPercent))) : null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="observatory-panel flex flex-col items-start justify-center gap-2 p-6"
    >
      <div className="flex w-full items-center justify-between gap-3 text-sm font-medium text-[var(--exo-text)]">
        <div className="flex items-center gap-3">
          <RefreshCw className="h-4 w-4 animate-spin shrink-0" aria-hidden="true" />
          <span>{title}</span>
        </div>
        {clamped !== null && (
          <span className="font-mono-tabular text-xs font-semibold text-[var(--exo-text)]">
            {clamped}%
          </span>
        )}
      </div>
      {detail && <p className="text-xs text-[var(--exo-text-secondary)]">{detail}</p>}
      {clamped !== null ? (
        <progress
          value={clamped}
          max={100}
          aria-label={title}
          className="mt-2 h-2 w-full overflow-hidden bg-zinc-200 dark:bg-zinc-800 [&::-webkit-progress-bar]:bg-zinc-200 dark:[&::-webkit-progress-bar]:bg-zinc-800 [&::-webkit-progress-value]:bg-black dark:[&::-webkit-progress-value]:bg-white [&::-moz-progress-bar]:bg-black dark:[&::-moz-progress-bar]:bg-white"
        />
      ) : (
        <div className="mt-2 grid w-full grid-cols-3 gap-3">
          <div className="h-2 bg-zinc-200 dark:bg-zinc-800/90" />
          <div className="h-2 bg-zinc-200/75 dark:bg-zinc-800/70" />
          <div className="h-2 bg-zinc-200/50 dark:bg-zinc-800/50" />
        </div>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="observatory-panel-subtle flex flex-col items-start gap-2.5 p-6">
      <div className="flex items-center gap-2.5 text-sm font-semibold text-[var(--exo-text)]">
        <Inbox className="h-4 w-4 text-[var(--exo-text-secondary)]" aria-hidden="true" />
        <span>{title}</span>
      </div>
      <p className="max-w-2xl text-sm leading-relaxed text-[var(--exo-text-secondary)]">
        {description}
      </p>
      {action && <div className="mt-1">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
  onDismiss,
}: {
  message: string;
  onRetry?: () => void;
  onDismiss?: () => void;
}) {
  return (
    <div
      role="alert"
      aria-live="assertive"
      className="flex flex-wrap items-center justify-between gap-4 border border-rose-600/40 bg-rose-50 px-4 py-3 text-sm text-rose-900 dark:border-rose-500/40 dark:bg-rose-950/25 dark:text-rose-200"
    >
      <div className="flex items-center gap-2.5">
        <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" aria-hidden="true" />
        <span>{message}</span>
      </div>
      <div className="flex items-center gap-3">
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="border border-rose-600/50 px-3 py-1 text-xs font-medium text-rose-900 transition-colors hover:bg-rose-500/15 dark:border-rose-400/50 dark:text-rose-100 whitespace-nowrap shrink-0"
          >
            Retry
          </button>
        )}
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            className="text-xs text-rose-700 underline-offset-2 hover:underline dark:text-rose-300 whitespace-nowrap shrink-0"
          >
            Dismiss
          </button>
        )}
      </div>
    </div>
  );
}

export function MetricTile({
  label,
  value,
  unit,
  delta,
  tone = 'neutral',
}: {
  label: string;
  value: string;
  unit?: string;
  delta?: string;
  tone?: 'neutral' | 'cyan' | 'amber' | 'emerald' | 'rose';
}) {
  const toneClass =
    tone === 'cyan'
      ? 'text-[var(--exo-text)]'
      : tone === 'amber'
        ? 'text-amber-700 dark:text-amber-300'
        : tone === 'emerald'
          ? 'text-emerald-700 dark:text-emerald-300'
          : tone === 'rose'
            ? 'text-rose-700 dark:text-rose-300'
            : 'text-[var(--exo-text)]';

  return (
    <div className="observatory-panel p-4">
      <div className="text-xs font-medium tracking-wide text-[var(--exo-text-secondary)]">{label}</div>
      <div className="mt-1.5 flex items-baseline">
        <span className={`font-mono-tabular text-2xl font-semibold ${toneClass}`}>{value}</span>
        {unit && (
          <span className="font-mono-tabular ml-1.5 text-xs text-[var(--exo-text-secondary)]">
            {unit}
          </span>
        )}
      </div>
      {delta && (
        <div className="font-mono-tabular mt-1 text-xs text-[var(--exo-text-secondary)]">{delta}</div>
      )}
    </div>
  );
}

export function ProvenanceStrip({
  sourceType,
  sourceDetail,
  extra,
}: {
  sourceType: 'Real NASA Observation' | 'NASA Archive Catalog' | 'Trained ML Artifact' | 'Empirical Audit';
  sourceDetail: string;
  extra?: string;
}) {
  const glyph =
    sourceType === 'Real NASA Observation'
      ? '●'
      : sourceType === 'NASA Archive Catalog'
        ? '◆'
        : sourceType === 'Trained ML Artifact'
          ? '▲'
          : '◇';

  const colorClass =
    sourceType === 'Real NASA Observation'
      ? 'text-[var(--exo-text)]'
      : sourceType === 'NASA Archive Catalog'
        ? 'text-emerald-700 dark:text-emerald-300'
        : sourceType === 'Trained ML Artifact'
          ? 'text-amber-700 dark:text-amber-300'
          : 'text-[var(--exo-text-secondary)]';

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--exo-text-secondary)]">
      <span className={`font-medium ${colorClass}`}>
        <span aria-hidden="true" className="mr-1.5">
          {glyph}
        </span>
        {sourceType}
      </span>
      <span aria-hidden="true">·</span>
      <span className="font-mono-tabular text-[var(--exo-text)]">{sourceDetail}</span>
      {extra && (
        <>
          <span aria-hidden="true">·</span>
          <span>{extra}</span>
        </>
      )}
    </div>
  );
}
