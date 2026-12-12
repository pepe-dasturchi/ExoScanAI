import { useEffect, useRef } from 'react';
import { useTheme } from '../../lib/theme';
import type { MlModelReport } from '../../types/exoscan';
import ChartCard from '../ui/ChartCard';

interface PlotlyFeatureImportanceProps {
  modelKey: string;
  modelReport: MlModelReport;
}

export default function PlotlyFeatureImportance({
  modelKey,
  modelReport,
}: PlotlyFeatureImportanceProps) {
  const barRef = useRef<HTMLDivElement | null>(null);
  const cmRef = useRef<HTMLDivElement | null>(null);
  const { plotlyTheme } = useTheme();

  useEffect(() => {
    let active = true;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active) return;
      const Plotly =
        (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ??
        PlotlyModule;

      const rawMap = modelReport.feature_importances ?? modelReport.feature_weights ?? null;
      if (barRef.current && rawMap) {
        const entries = Object.entries(rawMap)
          .sort((a, b) => Math.abs(a[1]) - Math.abs(b[1]))
          .slice(-12);

        void Plotly.react(
          barRef.current,
          [
            {
              type: 'bar',
              orientation: 'h',
              y: entries.map(([k]) => k),
              x: entries.map(([, v]) => v),
              marker: {
                color: entries.map(([, v]) => (v >= 0 ? plotlyTheme.cyan : plotlyTheme.amber)),
              },
              hovertemplate: '%{y}: %{x:.4f}<extra></extra>',
            },
          ],
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 18, r: 20, b: 44, l: 132 },
            xaxis: {
              title: {
                text: modelReport.feature_importances
                  ? 'Relative Feature Importance'
                  : 'Standardized Weight (Log-Odds)',
                standoff: 8,
              },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            yaxis: { gridcolor: plotlyTheme.gridColor },
          },
          { responsive: true, displaylogo: false },
        );
      }

      if (cmRef.current) {
        const cm = modelReport.test_metrics.confusion_matrix;
        const z = [
          [cm.fn, cm.tp],
          [cm.tn, cm.fp],
        ];
        void Plotly.react(
          cmRef.current,
          [
            {
              z,
              x: ['Predicted FP (0)', 'Predicted Confirmed (1)'],
              y: ['Actual Confirmed (1)', 'Actual FP (0)'],
              type: 'heatmap',
              colorscale: plotlyTheme.heatmapScale,
              showscale: false,
              text: [
                [`FN: ${cm.fn}`, `TP: ${cm.tp}`],
                [`TN: ${cm.tn}`, `FP: ${cm.fp}`],
              ] as unknown as string[],
              texttemplate: '%{text}',
              textfont: { color: plotlyTheme.heatmapText, size: 13, family: 'IBM Plex Mono, monospace' },
              hovertemplate: '%{y} / %{x}: %{z} KOIs<extra></extra>',
            },
          ],
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 24, r: 16, b: 48, l: 136 },
          },
          { responsive: true, displaylogo: false },
        );
      }
    });

    return () => {
      active = false;
    };
  }, [modelKey, modelReport, plotlyTheme]);

  const hasFeatures = Boolean(modelReport.feature_importances || modelReport.feature_weights);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
      <ChartCard
        title={modelReport.feature_importances ? 'Feature Importance Breakdown' : 'Model Feature Weights'}
        subtitle={modelReport.display_name}
        badgeText={modelReport.backend}
        guide={{
          plainEnglish:
            'Shows which physical properties of the star or transit dip influenced this model’s candidate ranking decisions most strongly.',
          howToRead:
            'Longer bars have larger influence. For Logistic Regression, monochrome high-contrast positive bars push toward Confirmed-Like while amber negative bars push toward False-Positive-Like.',
        }}
      >
        {hasFeatures ? (
          <div ref={barRef} className="h-[280px] w-full" />
        ) : (
          <div className="flex h-[280px] items-center justify-center bg-[var(--exo-surface-subtle)] p-6 text-xs text-[var(--exo-text-secondary)]">
            1D-CNN operates directly on 3-channel phase-folded light curves rather than scalar KOI catalog features.
          </div>
        )}
      </ChartCard>

      <ChartCard
        title="Hold-Out Test Confusion Matrix"
        subtitle={`Evaluated at validation-selected F1 threshold (${modelReport.test_metrics.threshold.toFixed(4)})`}
        badgeText={`F1 ${modelReport.test_metrics.f1.toFixed(3)}`}
        guide={{
          plainEnglish:
            'Summarizes how many unseen test signals were classified correctly versus missed or flagged incorrectly.',
          howToRead:
            'TP (True Positive) & TN (True Negative) are correct matches; FP (False Positive) are non-planets mistakenly flagged; FN (False Negative) are confirmed planets missed at this decision cutoff.',
          observationVsModel:
            'Counts depend directly on the chosen operating threshold and apply only to resolved binary KOIs (excluded CANDIDATEs are not included).',
        }}
      >
        <div ref={cmRef} className="h-[280px] w-full" />
      </ChartCard>
    </div>
  );
}
