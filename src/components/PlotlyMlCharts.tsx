import { useEffect, useRef, useState } from 'react';
import { useTheme } from '../lib/theme';
import type { MlEvaluationReport, MlModelReport, MlSampleView } from '../types/exoscan';
import ChartCard from './ui/ChartCard';

interface PlotlyMlChartsProps {
  tabularModels: Record<string, MlModelReport>;
  trackTitle?: string;
  cnnLossHistory: number[];
  sampleViews: MlSampleView[];
  report?: MlEvaluationReport | null;
}

export default function PlotlyMlCharts({
  tabularModels,
  trackTitle = 'Hold-Out Precision-Recall Curves (Unseen Test Stars)',
  cnnLossHistory,
  sampleViews,
  report = null,
}: PlotlyMlChartsProps) {
  const prRef = useRef<HTMLDivElement | null>(null);
  const lcViewRef = useRef<HTMLDivElement | null>(null);
  const lossRef = useRef<HTMLDivElement | null>(null);
  const calibRef = useRef<HTMLDivElement | null>(null);
  const tessRef = useRef<HTMLDivElement | null>(null);
  const [selectedSampleIdx, setSelectedSampleIdx] = useState(0);
  const { plotlyTheme } = useTheme();

  const selectedSample = sampleViews[selectedSampleIdx] ?? sampleViews[0] ?? null;

  const modelColors: Record<string, string> = {
    logistic_regression: plotlyTheme.slate,
    random_forest: plotlyTheme.cyan,
    xgboost: plotlyTheme.amber,
  };

  useEffect(() => {
    let active = true;

    void import('plotly.js-dist-min').then((PlotlyModule) => {
      if (!active) return;
      const Plotly =
        (PlotlyModule as unknown as { default?: typeof import('plotly.js-dist-min') }).default ??
        PlotlyModule;

      if (prRef.current && Object.keys(tabularModels).length > 0) {
        const traces = Object.entries(tabularModels).map(([key, model]) => ({
          x: model.test_metrics.pr_curve.recall,
          y: model.test_metrics.pr_curve.precision,
          type: 'scatter' as const,
          mode: 'lines' as const,
          name: `${model.display_name} (${model.test_metrics.pr_auc.toFixed(3)})`,
          line: {
            color: modelColors[key] ?? plotlyTheme.blue,
            width: key === 'random_forest' || key === 'xgboost' ? 2.5 : 2,
            dash: key === 'logistic_regression' ? ('dot' as const) : ('solid' as const),
          },
        }));

        void Plotly.react(
          prRef.current,
          traces,
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 28, r: 20, b: 48, l: 58 },
            legend: { orientation: 'h', y: 1.15, x: 0, font: { size: 10 } },
            xaxis: {
              title: { text: 'Recall (Unseen Test Stars)', standoff: 10 },
              range: [0, 1.02],
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            yaxis: {
              title: { text: 'Precision (Unseen Test Stars)', standoff: 10 },
              range: [0.45, 1.03],
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            hovermode: 'closest',
          },
          { responsive: true, displaylogo: false },
        );
      }

      if (lossRef.current && cnnLossHistory.length > 0) {
        void Plotly.react(
          lossRef.current,
          [
            {
              x: cnnLossHistory.map((_, idx) => idx + 1),
              y: cnnLossHistory,
              type: 'scatter',
              mode: 'lines+markers',
              name: 'Train Weighted BCE',
              line: { color: plotlyTheme.amber, width: 2 },
              marker: { size: 4, color: plotlyTheme.amber },
            },
          ],
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 20, r: 16, b: 46, l: 58 },
            xaxis: {
              title: { text: 'Training Epoch', standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            yaxis: {
              title: { text: 'Weighted BCE Loss', standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            hovermode: 'closest',
          },
          { responsive: true, displaylogo: false },
        );
      }

      if (calibRef.current) {
        const calibSource =
          report?.bls_photometric_track?.models && Object.keys(report.bls_photometric_track.models).length > 0
            ? report.bls_photometric_track.models
            : tabularModels;
        const rows = Object.entries(calibSource)
          .filter(([, mod]) => mod.test_metrics.platt_calibration)
          .map(([key, mod]) => ({
            key,
            name: mod.display_name.replace(' (BLS Photometric)', ''),
            rawEce: mod.test_metrics.calibration.ece,
            plattEce: mod.test_metrics.platt_calibration!.platt_test_calibration.ece,
            rawBrier: mod.test_metrics.calibration.brier_score,
            plattBrier: mod.test_metrics.platt_calibration!.platt_test_calibration.brier_score,
          }));

        if (rows.length > 0) {
          void Plotly.react(
            calibRef.current,
            [
              {
                x: rows.map((r) => r.name),
                y: rows.map((r) => r.rawEce),
                type: 'bar',
                name: 'Raw ECE (uncalibrated)',
                marker: { color: plotlyTheme.amber },
              },
              {
                x: rows.map((r) => r.name),
                y: rows.map((r) => r.plattEce),
                type: 'bar',
                name: 'Platt ECE (val-fitted)',
                marker: { color: plotlyTheme.cyan },
              },
              {
                x: rows.map((r) => r.name),
                y: rows.map((r) => r.rawBrier),
                type: 'bar',
                name: 'Raw Brier',
                marker: { color: plotlyTheme.slate },
              },
              {
                x: rows.map((r) => r.name),
                y: rows.map((r) => r.plattBrier),
                type: 'bar',
                name: 'Platt Brier',
                marker: { color: plotlyTheme.emerald },
              },
            ],
            {
              barmode: 'group',
              paper_bgcolor: plotlyTheme.paperBg,
              plot_bgcolor: plotlyTheme.plotBg,
              font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
              margin: { t: 28, r: 16, b: 48, l: 58 },
              legend: { orientation: 'h', y: 1.16, x: 0, font: { size: 10 } },
              xaxis: { gridcolor: plotlyTheme.gridColor },
              yaxis: {
                title: { text: 'Error (Lower = Better Calibrated)', standoff: 10 },
                gridcolor: plotlyTheme.gridColor,
                zerolinecolor: plotlyTheme.zeroColor,
              },
              hovermode: 'x unified',
            },
            { responsive: true, displaylogo: false },
          );
        }
      }

      if (tessRef.current && report?.cross_mission_tess_track && report?.bls_photometric_track) {
        const keplerModels = report.bls_photometric_track.models;
        const tessModels = report.cross_mission_tess_track.tabular_cross_mission_models;
        const labels: string[] = [];
        const keplerPr: number[] = [];
        const tessPr: number[] = [];

        (['logistic_regression', 'random_forest', 'xgboost'] as const).forEach((k) => {
          const km = keplerModels[k];
          const tm = tessModels[k];
          if (km && tm) {
            labels.push(km.display_name.replace(' (BLS Photometric)', ''));
            keplerPr.push(km.test_metrics.pr_auc);
            tessPr.push(tm.cp_kp_vs_fp_fa.pr_auc);
          }
        });

        const keplerCnn = report.lightcurve_cnn_track?.models?.cnn_1d?.test_metrics?.pr_auc;
        const tessCnn = report.cross_mission_tess_track.lightcurve_cnn_tess_evaluation?.metrics?.pr_auc;
        if (typeof keplerCnn === 'number' && typeof tessCnn === 'number') {
          labels.push('1D-CNN (Light Curve)');
          keplerPr.push(keplerCnn);
          tessPr.push(tessCnn);
        }

        if (labels.length > 0) {
          void Plotly.react(
            tessRef.current,
            [
              {
                x: labels,
                y: keplerPr,
                type: 'bar',
                name: 'Kepler Hold-Out Test PR-AUC',
                marker: { color: plotlyTheme.cyan },
              },
              {
                x: labels,
                y: tessPr,
                type: 'bar',
                name: 'Zero-Shot TESS TOI PR-AUC (CP+KP)',
                marker: { color: plotlyTheme.amber },
              },
            ],
            {
              barmode: 'group',
              paper_bgcolor: plotlyTheme.paperBg,
              plot_bgcolor: plotlyTheme.plotBg,
              font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
              margin: { t: 28, r: 16, b: 48, l: 58 },
              legend: { orientation: 'h', y: 1.15, x: 0, font: { size: 10 } },
              xaxis: { gridcolor: plotlyTheme.gridColor },
              yaxis: {
                title: { text: 'Precision-Recall AUC', standoff: 10 },
                range: [0, 1.05],
                gridcolor: plotlyTheme.gridColor,
                zerolinecolor: plotlyTheme.zeroColor,
              },
              hovermode: 'x unified',
            },
            { responsive: true, displaylogo: false },
          );
        }
      }

      if (lcViewRef.current && selectedSample) {
        const bins = selectedSample.local_view.map((_, i) => i);
        void Plotly.react(
          lcViewRef.current,
          [
            {
              x: bins,
              y: selectedSample.global_view,
              type: 'scatter',
              mode: 'lines',
              name: 'Global Phase [-0.5, 0.5]',
              line: { color: plotlyTheme.slate, width: 1.8 },
            },
            {
              x: bins,
              y: selectedSample.local_view,
              type: 'scatter',
              mode: 'lines',
              name: 'Local Transit Zoom',
              line: { color: plotlyTheme.cyan, width: 2.2 },
            },
            {
              x: bins,
              y: selectedSample.odd_even_diff,
              type: 'scatter',
              mode: 'lines',
              name: 'Odd − Even Diff',
              line: { color: plotlyTheme.amber, width: 1.5, dash: 'dot' },
            },
          ],
          {
            paper_bgcolor: plotlyTheme.paperBg,
            plot_bgcolor: plotlyTheme.plotBg,
            font: { color: plotlyTheme.fontColor, family: 'IBM Plex Mono, monospace', size: 11 },
            margin: { t: 28, r: 16, b: 46, l: 58 },
            legend: { orientation: 'h', y: 1.15, x: 0, font: { size: 10 } },
            xaxis: {
              title: { text: 'Resampled Phase Bin (0–63)', standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            yaxis: {
              title: { text: 'Scaled Normalized Depth', standoff: 10 },
              gridcolor: plotlyTheme.gridColor,
              zerolinecolor: plotlyTheme.zeroColor,
            },
            hovermode: 'closest',
          },
          { responsive: true, displaylogo: false },
        );
      }
    });

    const nodes = [prRef.current, lossRef.current, calibRef.current, tessRef.current, lcViewRef.current].filter(
      (n): n is HTMLDivElement => Boolean(n),
    );
    const ro = new ResizeObserver(() => {
      void import('plotly.js-dist-min').then((m) => {
        const P = (m as unknown as { default?: typeof import('plotly.js-dist-min') }).default ?? m;
        for (const n of nodes) {
          P.Plots.resize(n);
        }
      });
    });
    for (const n of nodes) ro.observe(n);

    return () => {
      active = false;
      ro.disconnect();
    };
  }, [tabularModels, cnnLossHistory, selectedSample, report, plotlyTheme]);

  const hasCalibration = Boolean(
    report?.bls_photometric_track ||
      Object.values(tabularModels).some((m) => Boolean(m.test_metrics.platt_calibration)),
  );
  const hasTessComparison = Boolean(report?.cross_mission_tess_track && report?.bls_photometric_track);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <ChartCard
          title={trackTitle}
          subtitle="Precision-Recall trade-off measured strictly on star-grouped hold-out KOIs"
          badgeText="Test Split PR-AUC"
          guide={{
            plainEnglish:
              'A Precision-Recall curve shows how reliably a classifier separates real confirmed planets from false positives across every score cutoff.',
            howToRead:
              'Curves hugging the top-right corner achieve both high recall (catching real planets) and high precision (avoiding false alarms). Numbers in the legend are the area under each curve (PR-AUC).',
            observationVsModel:
              'Evaluated on held-out Kepler host stars never seen during training or hyperparameter tuning.',
          }}
        >
          <div ref={prRef} className="h-[310px] w-full cursor-crosshair" />
        </ChartCard>

        <ChartCard
          title="1D-CNN Training Convergence (Weighted BCE)"
          subtitle="Epoch-by-epoch training loss on 3-channel phase-folded Kepler FITS light curves"
          badgeText={`${cnnLossHistory.length} epochs`}
          guide={{
            plainEnglish:
              'Tracks how the PyTorch 1D Convolutional Neural Network reduced its classification error during training on real Kepler FITS shapes.',
            howToRead:
              'A smooth downward curve leveling near the end indicates stable optimization; class-balanced Binary Cross-Entropy compensates for unequal planet vs. false-positive sample counts.',
          }}
        >
          <div ref={lossRef} className="h-[310px] w-full cursor-crosshair" />
        </ChartCard>
      </div>

      {(hasCalibration || hasTessComparison) && (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
          {hasCalibration && (
            <ChartCard
              title="Calibration Audit: Raw vs. Platt Sigmoid Recalibration"
              subtitle="Expected Calibration Error (ECE) & Brier Score on Kepler Hold-Out Test (lower is better)"
              badgeText="Validation-fitted Platt"
              guide={{
                plainEnglish:
                  'Tree models and uncalibrated classifiers often output overly confident scores near 0 or 1. Platt scaling uses held-out validation labels to make probabilities better match empirical error rates.',
                howToRead:
                  'Compare the amber bars (raw uncalibrated ECE) against teal bars (Platt-recalibrated ECE). Remember: even calibrated scores remain cohort-conditioned on KOIs (~37% confirmed rate), not blind survey priors.',
              }}
            >
              <div ref={calibRef} className="h-[310px] w-full cursor-crosshair" />
            </ChartCard>
          )}

          {hasTessComparison && (
            <ChartCard
              title="Cross-Mission Shift: Kepler Hold-Out vs. Zero-Shot TESS"
              subtitle="Exact 9-feature BLS models & 1D-CNN evaluated out-of-distribution on non-Kepler TESS TOIs"
              badgeText={`N=${report?.cross_mission_tess_track?.cohort_stats.total_clean_tois ?? '—'} TESS TOIs`}
              guide={{
                plainEnglish:
                  'Models trained on Kepler stars lose accuracy when tested zero-shot on NASA TESS stars because TESS observes shorter 27-day windows, brighter stars, and larger camera pixels.',
                howToRead:
                  'Teal bars show Kepler hold-out PR-AUC (~0.93–0.94); amber bars show zero-shot TESS PR-AUC (~0.69–0.72). Treat TESS ML scores strictly as exploratory prioritization signals.',
              }}
            >
              <div ref={tessRef} className="h-[310px] w-full cursor-crosshair" />
            </ChartCard>
          )}
        </div>
      )}

      {selectedSample && (
        <ChartCard
          title={`1D-CNN 3-Channel Phase-Folded Input View (${selectedSample.kepoi_name})`}
          subtitle={`KIC ${selectedSample.kepid} · ${selectedSample.label === 1 ? 'CONFIRMED (1)' : 'FALSE POSITIVE (0)'} · ${selectedSample.source_fits}`}
          controls={
            <select
              aria-label="Select Test Light Curve Sample"
              value={selectedSampleIdx}
              onChange={(e) => setSelectedSampleIdx(Number(e.target.value))}
              className="exo-input px-2.5 py-1 text-xs font-mono-tabular"
            >
              {sampleViews.map((sv, idx) => (
                <option key={sv.kepoi_name} value={idx}>
                  {sv.kepoi_name} ({sv.label === 1 ? 'Confirmed' : 'False Pos'})
                </option>
              ))}
            </select>
          }
          guide={{
            plainEnglish:
              'Shows the exact three brightness channels fed into the PyTorch 1D-CNN for a real held-out Kepler test star.',
            howToRead:
              'The grey curve compresses the full orbit [-0.5, +0.5]; the teal curve zooms onto the central transit dip; the dotted amber curve subtracts odd transits from even transits—large odd-even asymmetry warns of an eclipsing binary star.',
          }}
        >
          <div ref={lcViewRef} className="h-[300px] w-full cursor-crosshair" />
        </ChartCard>
      )}
    </div>
  );
}
