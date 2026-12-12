import { useCallback, useEffect, useState } from 'react';
import AppShell, { type ObservatoryPageId } from './components/layout/AppShell';
import OnboardingTour from './components/onboarding/OnboardingTour';
import MethodologyDocsPage from './components/pages/MethodologyDocsPage';
import ModelEvaluationPage, { type ModelEvalTab } from './components/pages/ModelEvaluationPage';
import OverviewDashboard from './components/pages/OverviewDashboard';
import SignalAnalysis from './components/pages/SignalAnalysis';
import TargetSearchPage, { type TargetSearchTab } from './components/pages/TargetSearchPage';
import WelcomePage from './components/pages/WelcomePage';
import ErrorBoundary from './components/ui/ErrorBoundary';
import {
  fetchCachedObservations,
  fetchCandidates,
  fetchExperiments,
  fetchHealth,
  fetchModels,
  fetchSeedTargets,
  fetchTargetDetail,
} from './lib/api';
import type {
  ActivityEvent,
  DetectionAnalysisPayload,
  HealthStatus,
  KoiCandidateEntry,
  MlEvaluationReport,
  ModelArtifactSummary,
  ProvenanceRecord,
  SeedTarget,
  TargetDetailResponse,
} from './types/exoscan';

const TOUR_STORAGE_KEY = 'exoscan_tour_completed_v1';

interface ParsedRoute {
  page: ObservatoryPageId;
  targetTab?: TargetSearchTab;
  evalTab?: ModelEvalTab;
}

function parseHashRoute(): ParsedRoute {
  const hash = window.location.hash.replace(/^#/, '');
  switch (hash) {
    case 'welcome':
      return { page: 'welcome' };
    case 'overview':
      return { page: 'overview' };
    case 'targets':
      return { page: 'targets', targetTab: 'resolver' };
    case 'candidates':
      return { page: 'targets', targetTab: 'catalog' };
    case 'analysis':
      return { page: 'analysis' };
    case 'evaluation':
    case 'ai-lab':
      return { page: 'evaluation', evalTab: 'vetting' };
    case 'research':
      return { page: 'evaluation', evalTab: 'benchmarks' };
    case 'docs':
      return { page: 'docs' };
    default:
      return { page: 'welcome' };
  }
}

function shouldAutoLaunchTour(): boolean {
  try {
    return window.localStorage.getItem(TOUR_STORAGE_KEY) !== 'true';
  } catch {
    return false;
  }
}

export default function App() {
  const initial = parseHashRoute();
  const [activePage, setActivePage] = useState<ObservatoryPageId>(initial.page);
  const [targetSearchTab, setTargetSearchTab] = useState<TargetSearchTab>(
    initial.targetTab ?? 'resolver',
  );
  const [modelEvalTab, setModelEvalTab] = useState<ModelEvalTab>(initial.evalTab ?? 'vetting');
  const [tourOpen, setTourOpen] = useState<boolean>(shouldAutoLaunchTour);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [seeds, setSeeds] = useState<SeedTarget[]>([]);
  const [cachedObservations, setCachedObservations] = useState<ProvenanceRecord[]>([]);
  const [overviewCandidates, setOverviewCandidates] = useState<KoiCandidateEntry[]>([]);
  const [models, setModels] = useState<ModelArtifactSummary[]>([]);
  const [availableRuns, setAvailableRuns] = useState<string[]>(['latest']);
  const [selectedRunId, setSelectedRunId] = useState<string>('latest');
  const [mlReport, setMlReport] = useState<MlEvaluationReport | null>(null);

  const [activeTargetId, setActiveTargetId] = useState<string>('Kepler-10');
  const [targetDetail, setTargetDetail] = useState<TargetDetailResponse | null>(null);
  const [analysisProduct, setAnalysisProduct] = useState<string | undefined>(undefined);
  const [analysisPeriod, setAnalysisPeriod] = useState<number | null>(null);
  const [analysisResult, setAnalysisResult] = useState<DetectionAnalysisPayload | null>(null);

  const [aiTargetOrKepoi, setAiTargetOrKepoi] = useState<string>('K00072.01');
  const [queuedCnnChannels, setQueuedCnnChannels] = useState<{
    targetId: string;
    channels: number[][];
  } | null>(null);
  const [queuedExtractedFeatures, setQueuedExtractedFeatures] = useState<{
    targetId: string;
    features: Record<string, number | null>;
    preferredModel?: 'random_forest' | 'xgboost' | 'logistic_regression';
  } | null>(null);

  const [activityLog, setActivityLog] = useState<ActivityEvent[]>([]);
  const [loadingOverview, setLoadingOverview] = useState<boolean>(true);
  const [loadingExperiments, setLoadingExperiments] = useState<boolean>(false);
  const [mlError, setMlError] = useState<string | null>(null);
  const [retraining, setRetraining] = useState<boolean>(false);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const navigateTo = useCallback((page: ObservatoryPageId) => {
    setActivePage(page);
    if (window.location.hash !== `#${page}`) {
      window.history.pushState(null, '', `#${page}`);
    }
  }, []);

  useEffect(() => {
    const onHash = () => {
      const parsed = parseHashRoute();
      setActivePage(parsed.page);
      if (parsed.targetTab) setTargetSearchTab(parsed.targetTab);
      if (parsed.evalTab) setModelEvalTab(parsed.evalTab);
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const handleCloseTour = useCallback(() => {
    setTourOpen(false);
    try {
      window.localStorage.setItem(TOUR_STORAGE_KEY, 'true');
    } catch {
    }
  }, []);

  const appendActivity = useCallback(
    (
      action: string,
      target: string,
      detail: string,
      sourceKind: ActivityEvent['sourceKind'],
    ) => {
      setActivityLog((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          timestampUtc: new Date().toISOString(),
          action,
          target,
          detail,
          sourceKind,
        },
        ...prev.slice(0, 14),
      ]);
    },
    [],
  );

  const loadExperimentsForRun = useCallback(async (runId: string) => {
    setLoadingExperiments(true);
    setMlError(null);
    try {
      const exp = await fetchExperiments(runId);
      setAvailableRuns(exp.available_runs);
      setSelectedRunId(exp.selected_run_id);
      setMlReport(exp.report);
      const modelsResp = await fetchModels(runId);
      setModels(modelsResp.models);
    } catch (err) {
      setModels([]);
      setMlReport(null);
      setMlError(err instanceof Error ? err.message : 'Unable to load ML experiment artifacts.');
    } finally {
      setLoadingExperiments(false);
    }
  }, []);

  const refreshObservatory = useCallback(async () => {
    setLoadingOverview(true);
    setOverviewError(null);
    try {
      const [h, seedList, cachedList, candResp] = await Promise.all([
        fetchHealth().catch(() => null),
        fetchSeedTargets().catch(() => []),
        fetchCachedObservations().catch(() => []),
        fetchCandidates({ disposition: 'ALL', limit: 60 }).catch(() => null),
      ]);
      if (h) setHealth(h);
      setSeeds(seedList);
      setCachedObservations(cachedList);
      if (candResp) setOverviewCandidates(candResp.candidates);
      await loadExperimentsForRun(selectedRunId);
    } catch (err) {
      setOverviewError(
        err instanceof Error ? err.message : 'Unable to synchronize backend observatory data.',
      );
    } finally {
      setLoadingOverview(false);
    }
  }, [loadExperimentsForRun, selectedRunId]);

  useEffect(() => {
    void refreshObservatory();
  }, [refreshObservatory]);

  const handleInspectTarget = useCallback(
    async (targetId: string, destination: 'targets' | 'analysis' = 'targets') => {
      setActiveTargetId(targetId);
      if (destination === 'targets') {
        setTargetSearchTab('resolver');
      }
      navigateTo(destination);
      if (destination === 'targets') {
        try {
          const detail = await fetchTargetDetail(targetId, true);
          setTargetDetail(detail);
        } catch {
        }
      }
    },
    [navigateTo],
  );

  const handleRetrainExperiment = useCallback(async () => {
    setRetraining(true);
    try {
      const res = await fetch('/api/ml/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          limit_per_class: 300,
          max_lc_stars_per_class: 14,
          seed: 42,
          run_id: 'latest',
        }),
      });
      if (!res.ok) throw new Error(`Training failed (${res.status})`);
      await loadExperimentsForRun('latest');
      appendActivity('ML Benchmark Retrained', 'KOI Cohort', '4 models evaluated', 'ML Artifact');
    } finally {
      setRetraining(false);
    }
  }, [appendActivity, loadExperimentsForRun]);

  return (
    <AppShell
      activePage={activePage}
      onSelectPage={navigateTo}
      activeTargetLabel={activeTargetId}
      health={health}
      onPrimaryAnalyze={() => navigateTo('analysis')}
      onStartTour={() => setTourOpen(true)}
    >
      <OnboardingTour
        isOpen={tourOpen}
        onClose={handleCloseTour}
        onJumpToPage={(page) => navigateTo(page)}
      />

      <ErrorBoundary>
        {activePage === 'welcome' && (
          <WelcomePage
            health={health}
            mlReport={mlReport}
            cachedObservations={cachedObservations}
            onNavigate={navigateTo}
            onInspectTarget={(tid, dest) => void handleInspectTarget(tid, dest ?? 'analysis')}
            onStartTour={() => setTourOpen(true)}
          />
        )}

        {activePage === 'overview' && (
          <OverviewDashboard
            health={health}
            cachedObservations={cachedObservations}
            candidates={overviewCandidates}
            models={models}
            seeds={seeds}
            activityLog={activityLog}
            loading={loadingOverview}
            error={overviewError}
            onRefresh={() => void refreshObservatory()}
            onNavigate={navigateTo}
            onInspectTarget={(tid, page) => void handleInspectTarget(tid, page ?? 'analysis')}
          />
        )}

        {activePage === 'targets' && (
          <TargetSearchPage
            initialTab={targetSearchTab}
            seeds={seeds}
            selectedTargetId={activeTargetId}
            targetDetail={targetDetail}
            onTargetDetailLoaded={(detail) => {
              setTargetDetail(detail);
              setActiveTargetId(detail.target.canonical_name);
            }}
            onLogActivity={appendActivity}
            onAnalyzeProduct={(tid, prod, per) => {
              setActiveTargetId(tid);
              setAnalysisProduct(prod);
              setAnalysisPeriod(per ?? null);
              navigateTo('analysis');
            }}
            onScoreKepoi={(kepoi) => {
              setAiTargetOrKepoi(kepoi);
              setQueuedCnnChannels(null);
              setQueuedExtractedFeatures(null);
              setModelEvalTab('vetting');
              navigateTo('evaluation');
            }}
            onInspectHost={(kicId, periodDays) => {
              setActiveTargetId(`KIC ${kicId}`);
              setAnalysisProduct(undefined);
              setAnalysisPeriod(periodDays ?? null);
              navigateTo('analysis');
            }}
          />
        )}

        {activePage === 'analysis' && (
          <SignalAnalysis
            key={`${activeTargetId}:${analysisProduct ?? ''}`}
            initialTargetId={activeTargetId}
            initialProductFilename={analysisProduct}
            initialPeriodDays={analysisPeriod}
            analysisResult={analysisResult}
            onAnalysisComplete={(payload) => {
              setAnalysisResult(payload);
              setActiveTargetId(payload.target.canonical_name);
              void fetchCachedObservations().then(setCachedObservations).catch(() => {});
            }}
            onLogActivity={appendActivity}
            onSendChannelsToCnn={(tid, channels, extractedFeatures, mlModel) => {
              setQueuedCnnChannels({ targetId: tid, channels });
              setQueuedExtractedFeatures(
                extractedFeatures
                  ? { targetId: tid, features: extractedFeatures, preferredModel: mlModel }
                  : null,
              );
              setAiTargetOrKepoi(tid);
              setModelEvalTab('vetting');
              navigateTo('evaluation');
            }}
          />
        )}

        {activePage === 'evaluation' && (
          <ModelEvaluationPage
            initialTab={modelEvalTab}
            models={models}
            availableRuns={availableRuns}
            selectedRunId={selectedRunId}
            mlReport={mlReport}
            initialKepoiOrTarget={aiTargetOrKepoi}
            queuedCnnChannels={queuedCnnChannels}
            queuedExtractedFeatures={queuedExtractedFeatures}
            loadingExperiments={loadingExperiments}
            mlError={mlError}
            onSelectRun={(runId) => void loadExperimentsForRun(runId)}
            onRetrainRun={() => void handleRetrainExperiment()}
            retraining={retraining}
            onLogActivity={appendActivity}
          />
        )}

        {activePage === 'docs' && (
          <MethodologyDocsPage report={mlReport} onStartTour={() => setTourOpen(true)} />
        )}
      </ErrorBoundary>
    </AppShell>
  );
}
