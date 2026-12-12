import { execFile, spawn, type ChildProcess } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { promisify } from 'node:util';
import dotenv from 'dotenv';
import express from 'express';
import type { NextFunction, Request, Response } from 'express';

dotenv.config();

const execFileAsync = promisify(execFile);

const ROOT_DIR = process.cwd();
const MONOREPO_DIR = path.resolve(ROOT_DIR, 'exo-scan');
const BACKEND_DIR = path.resolve(MONOREPO_DIR, 'backend');
const VENV_PYTHON = process.platform === 'win32'
  ? path.resolve(MONOREPO_DIR, '.venv', 'Scripts', 'python.exe')
  : path.resolve(MONOREPO_DIR, '.venv', 'bin', 'python');
const TMP_VENV_PYTHON = process.platform === 'win32'
  ? 'C:\\tmp\\exoscan-venv\\Scripts\\python.exe'
  : '/tmp/exoscan-venv/bin/python';
const PYTHON_BIN = process.env.EXO_SCAN_PYTHON
  ? process.env.EXO_SCAN_PYTHON
  : fs.existsSync(VENV_PYTHON)
    ? VENV_PYTHON
    : fs.existsSync(TMP_VENV_PYTHON)
      ? TMP_VENV_PYTHON
      : 'python3';

const DATA_DIR = process.env.EXO_SCAN_DATA_DIR
  ? path.resolve(process.env.EXO_SCAN_DATA_DIR)
  : path.resolve(MONOREPO_DIR, 'data');
const RAW_DATA_DIR = path.resolve(DATA_DIR, 'raw');

const TARGET_REGEX = /^[A-Za-z0-9\s+\-._]{2,64}$/;
const FILENAME_REGEX = /^[A-Za-z0-9\-._]{4,128}\.fits$/;
const ALLOWED_MISSIONS = new Set(['Kepler', 'K2', 'TESS']);
const ALLOWED_CADENCES = new Set(['long', 'short', 'any']);

function validateTarget(raw: unknown): string {
  if (typeof raw !== 'string') {
    throw new Error('Target identifier must be a string.');
  }
  const cleaned = raw.trim().replace(/\s+/g, ' ');
  if (!TARGET_REGEX.test(cleaned)) {
    throw new Error('Invalid astronomical identifier. Use e.g. "Kepler-10" or "KIC 11904151".');
  }
  return cleaned;
}

class BridgeTimeoutError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'BridgeTimeoutError';
  }
}

function isTimeoutError(err: unknown): boolean {
  if (err instanceof BridgeTimeoutError) return true;
  if (err && typeof err === 'object') {
    const e = err as {
      name?: string;
      killed?: boolean;
      signal?: string;
      code?: string | number;
      message?: string;
    };
    if (e.name === 'AbortError') return true;
    if (e.killed && e.signal === 'SIGTERM') return true;
    if (e.code === 'ETIMEDOUT' || e.code === 'ABORT_ERR') return true;
    if (typeof e.message === 'string' && /timed?\s*out/i.test(e.message)) return true;
  }
  return false;
}

function extractBridgeError(payload: Record<string, unknown>): {
  message: string;
  code: string;
  statusCode: number;
} {
  const errField = payload.error;
  if (errField && typeof errField === 'object') {
    const obj = errField as Record<string, unknown>;
    return {
      message: typeof obj.message === 'string' ? obj.message : 'Backend pipeline operation failed.',
      code: typeof obj.code === 'string' ? obj.code : 'BACKEND_ERROR',
      statusCode: typeof obj.status_code === 'number' ? obj.status_code : 500,
    };
  }
  if (typeof errField === 'string' && errField.trim()) {
    return { message: errField, code: 'BACKEND_ERROR', statusCode: 500 };
  }
  return { message: 'Backend pipeline operation failed.', code: 'BACKEND_ERROR', statusCode: 500 };
}

function getPythonEnv(extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  return {
    ...process.env,
    PYTHONPATH: `${BACKEND_DIR}${path.delimiter}${MONOREPO_DIR}`,
    EXO_SCAN_DATA_DIR: DATA_DIR,
    ...extra,
  };
}

async function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 18765;
      srv.close(() => resolve(port));
    });
  });
}

class PersistentFastApiWorker {
  private proc: ChildProcess | null = null;
  private port: number | null = null;
  private ready = false;
  private startPromise: Promise<string | null> | null = null;
  private shuttingDown = false;

  async ensureUrl(waitMs = 15_000): Promise<string | null> {
    if (this.shuttingDown) return null;
    if (this.ready && this.port !== null && this.proc && this.proc.exitCode === null) {
      return `http://127.0.0.1:${this.port}`;
    }
    if (!this.startPromise) {
      this.startPromise = this.startWorker(waitMs).finally(() => {
        this.startPromise = null;
      });
    }
    return this.startPromise;
  }

  private async startWorker(waitMs: number): Promise<string | null> {
    try {
      const port = await getFreePort();
      this.port = port;
      this.ready = false;

      const child = spawn(
        PYTHON_BIN,
        [
          '-m',
          'uvicorn',
          'app.main:app',
          '--host',
          '127.0.0.1',
          '--port',
          String(port),
          '--log-level',
          'warning',
        ],
        {
          cwd: BACKEND_DIR,
          env: getPythonEnv(),
          stdio: ['ignore', 'pipe', 'pipe'],
        },
      );
      this.proc = child;

      child.stderr?.on('data', (chunk: Buffer) => {
        const msg = chunk.toString('utf8').trim();
        if (msg && process.env.EXO_SCAN_DEBUG_WORKER === '1') {
          console.error('[FastAPI Worker stderr]', msg);
        }
      });

      child.on('exit', () => {
        this.ready = false;
        this.proc = null;
        this.port = null;
      });

      const baseUrl = `http://127.0.0.1:${port}`;
      const deadline = Date.now() + waitMs;
      while (Date.now() < deadline) {
        if (this.shuttingDown || child.exitCode !== null) {
          return null;
        }
        try {
          const ctrl = new AbortController();
          const timer = setTimeout(() => ctrl.abort(), 1500);
          const res = await fetch(`${baseUrl}/health`, { signal: ctrl.signal });
          clearTimeout(timer);
          if (res.ok) {
            this.ready = true;
            return baseUrl;
          }
        } catch {
        }
        await new Promise((r) => setTimeout(r, 200));
      }
      return null;
    } catch {
      return null;
    }
  }

  stop(): void {
    this.shuttingDown = true;
    this.ready = false;
    if (this.proc && this.proc.exitCode === null) {
      try {
        this.proc.kill('SIGTERM');
      } catch {
      }
    }
    this.proc = null;
    this.port = null;
  }
}

const fastApiWorker = new PersistentFastApiWorker();

async function proxyJsonToWorker(
  req: Request,
  targetPathWithQuery: string,
  timeoutMs: number,
  bodyOverride?: unknown,
): Promise<BridgeResult | null> {
  const baseUrl = await fastApiWorker.ensureUrl(15_000);
  if (!baseUrl) return null;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const method = req.method.toUpperCase();
    const init: RequestInit = {
      method,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(method !== 'GET' && method !== 'HEAD' ? { 'Content-Type': 'application/json' } : {}),
      },
    };
    if (method !== 'GET' && method !== 'HEAD') {
      init.body = JSON.stringify(bodyOverride ?? req.body ?? {});
    }
    const response = await fetch(`${baseUrl}${targetPathWithQuery}`, init);
    const text = await response.text();
    const payload = text ? (JSON.parse(text) as Record<string, unknown>) : {};
    return { status_code: response.status, payload };
  } catch (err) {
    if (isTimeoutError(err)) {
      throw new BridgeTimeoutError(`Backend request "${targetPathWithQuery}" exceeded ${Math.round(timeoutMs / 1000)}s timeout.`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function runAcquireCli(args: string[], timeoutMs = 60_000): Promise<Record<string, unknown>> {
  const { stdout } = await execFileAsync(PYTHON_BIN, ['-m', 'app.cli', '--json', ...args], {
    cwd: BACKEND_DIR,
    env: getPythonEnv(),
    timeout: timeoutMs,
    maxBuffer: 15 * 1024 * 1024,
  });
  return JSON.parse(stdout) as Record<string, unknown>;
}

interface BridgeResult {
  status_code: number;
  payload: Record<string, unknown>;
}

interface BridgeProgressEvent {
  stage: string;
  percent: number;
  detail?: string;
}

async function runBackendBridge(
  action: string,
  payload: Record<string, unknown> = {},
  timeoutMs = 90_000,
  onProgress?: (ev: BridgeProgressEvent) => void,
): Promise<BridgeResult> {
  if (!onProgress) {
    const { stdout } = await execFileAsync(
      PYTHON_BIN,
      ['-m', 'app.backend_bridge', action, '--payload-json', JSON.stringify(payload)],
      {
        cwd: BACKEND_DIR,
        env: getPythonEnv(),
        timeout: timeoutMs,
        maxBuffer: 20 * 1024 * 1024,
      },
    );
    return JSON.parse(stdout) as BridgeResult;
  }

  return new Promise<BridgeResult>((resolve, reject) => {
    const child = spawn(
      PYTHON_BIN,
      ['-m', 'app.backend_bridge', action, '--payload-json', JSON.stringify(payload)],
      {
        cwd: BACKEND_DIR,
        env: getPythonEnv(),
      },
    );

    const stdoutChunks: Buffer[] = [];
    let stdoutBytes = 0;
    const maxStdoutBytes = 25 * 1024 * 1024;
    let stderrBuf = '';
    const rawStderrLines: string[] = [];
    let settled = false;

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill('SIGKILL');
      reject(new BridgeTimeoutError(`Backend action "${action}" exceeded ${Math.round(timeoutMs / 1000)}s timeout.`));
    }, timeoutMs);

    child.stdout.on('data', (chunk: Buffer) => {
      stdoutBytes += chunk.length;
      if (stdoutBytes <= maxStdoutBytes) {
        stdoutChunks.push(chunk);
      }
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderrBuf += chunk.toString('utf8');
      let nlIdx = stderrBuf.indexOf('\n');
      while (nlIdx !== -1) {
        const line = stderrBuf.slice(0, nlIdx).trim();
        stderrBuf = stderrBuf.slice(nlIdx + 1);
        if (line.startsWith('EXO_SCAN_PROGRESS:')) {
          try {
            const ev = JSON.parse(line.slice('EXO_SCAN_PROGRESS:'.length)) as BridgeProgressEvent;
            if (ev && typeof ev.stage === 'string') {
              onProgress(ev);
            }
          } catch {
          }
        } else if (line) {
          rawStderrLines.push(line);
        }
        nlIdx = stderrBuf.indexOf('\n');
      }
    });

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(err);
    });

    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      const outStr = Buffer.concat(stdoutChunks).toString('utf8').trim();
      if (!outStr) {
        const msg = rawStderrLines.slice(-3).join(' | ') || `Backend process exited with code ${code}`;
        reject(new Error(msg));
        return;
      }
      try {
        resolve(JSON.parse(outStr) as BridgeResult);
      } catch {
        reject(new Error(`Invalid JSON output from backend bridge (${code}): ${outStr.slice(0, 200)}`));
      }
    });
  });
}

interface AsyncJobEntry {
  job_id: string;
  job_type: string;
  target: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  created_at_utc: string;
  updated_at_utc: string;
  progress_stage: string;
  progress_percent: number;
  progress_detail: string | null;
  result: Record<string, unknown> | null;
  error: string | null;
  error_code?: string | null;
  error_status_code?: number | null;
  metadata: Record<string, unknown>;
}

const detectionJobs = new Map<string, AsyncJobEntry>();

function listCachedProvenance(): Array<Record<string, unknown>> {
  const indexPath = path.join(RAW_DATA_DIR, 'cache_index.json');
  if (!fs.existsSync(indexPath)) return [];
  try {
    const index = JSON.parse(fs.readFileSync(indexPath, 'utf8')) as {
      entries?: Record<string, { provenance_path?: string }>;
    };
    const items: Array<Record<string, unknown>> = [];
    for (const entry of Object.values(index.entries ?? {})) {
      if (!entry.provenance_path) continue;
      const resolved = path.resolve(RAW_DATA_DIR, entry.provenance_path);
      if (!resolved.startsWith(RAW_DATA_DIR + path.sep) || !fs.existsSync(resolved)) continue;
      items.push(JSON.parse(fs.readFileSync(resolved, 'utf8')) as Record<string, unknown>);
    }
    return items;
  } catch {
    return [];
  }
}

function findFileInsideDir(baseDir: string, filename: string): string | null {
  const resolvedBase = path.resolve(baseDir);
  if (!fs.existsSync(resolvedBase)) return null;
  const stack: string[] = [resolvedBase];
  while (stack.length > 0) {
    const current = stack.pop() as string;
    for (const entry of fs.readdirSync(current, { withFileTypes: true })) {
      const candidate = path.resolve(current, entry.name);
      if (!candidate.startsWith(resolvedBase + path.sep)) continue;
      if (entry.isDirectory()) {
        stack.push(candidate);
      } else if (entry.isFile() && entry.name === filename) {
        return candidate;
      }
    }
  }
  return null;
}

async function createServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use((_req: Request, res: Response, next: NextFunction) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
    next();
  });
  app.use(express.json({ limit: '1mb' }));

  // Warm the persistent .venv FastAPI worker in the background on startup
  void fastApiWorker.ensureUrl(15_000);

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ status: 'ok', service: 'exo-scan-workbench' });
  });

  app.get('/api/acquisition/seeds', async (_req: Request, res: Response) => {
    try {
      const payload = await runAcquireCli(['seeds']);
      res.json(payload);
    } catch {
      res.status(500).json({ error: 'Failed to load seed targets.' });
    }
  });

  app.get('/api/acquisition/search', async (req: Request, res: Response) => {
    try {
      const target = validateTarget(req.query.target);
      const payload = await runAcquireCli(['search', target]);
      if (payload.error) {
        res.status(404).json(payload);
        return;
      }
      res.json(payload);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid target search' });
    }
  });

  app.get('/api/acquisition/observations', async (req: Request, res: Response) => {
    try {
      const target = validateTarget(req.query.target);
      const mission = typeof req.query.mission === 'string' && ALLOWED_MISSIONS.has(req.query.mission)
        ? req.query.mission
        : 'Kepler';
      const cadence = typeof req.query.cadence === 'string' && ALLOWED_CADENCES.has(req.query.cadence)
        ? req.query.cadence
        : 'long';

      const payload = await runAcquireCli(['list', target, '--mission', mission, '--cadence', cadence]);
      if (payload.error) {
        res.status(404).json(payload);
        return;
      }
      res.json(payload);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Observation query failed' });
    }
  });

  app.post('/api/acquisition/download', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        target?: unknown;
        mission?: unknown;
        cadence?: unknown;
        max_files?: unknown;
        product_filename?: unknown;
        refresh?: unknown;
      };
      const target = validateTarget(body.target);
      const mission = typeof body.mission === 'string' && ALLOWED_MISSIONS.has(body.mission)
        ? body.mission
        : 'Kepler';
      const cadence = typeof body.cadence === 'string' && ALLOWED_CADENCES.has(body.cadence)
        ? body.cadence
        : 'long';
      const maxFilesNum = typeof body.max_files === 'number' ? Math.min(Math.max(1, Math.floor(body.max_files)), 5) : 1;

      const args = [
        'download',
        target,
        '--mission',
        mission,
        '--cadence',
        cadence,
        '--max-files',
        String(maxFilesNum),
        '--include-series',
        '--max-points',
        '2500',
      ];

      if (typeof body.product_filename === 'string' && body.product_filename.trim()) {
        const cleanProduct = body.product_filename.trim();
        if (!FILENAME_REGEX.test(cleanProduct)) {
          res.status(400).json({ error: 'Invalid FITS product filename format.' });
          return;
        }
        args.push('--product', cleanProduct);
      }
      if (body.refresh === true) {
        args.push('--refresh');
      }

      const payload = await runAcquireCli(args);
      if (payload.error) {
        res.status(422).json(payload);
        return;
      }
      res.json(payload);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Download failed' });
    }
  });

  app.get('/api/acquisition/cache', (_req: Request, res: Response) => {
    res.json({ cached: listCachedProvenance() });
  });

  app.post('/api/preprocessing/run', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        fits_filename?: unknown;
        flux_channel?: unknown;
        quality_mask_mode?: unknown;
        normalization_mode?: unknown;
        sigma_upper?: unknown;
        sigma_lower?: unknown;
        protect_coherent_dips?: unknown;
        detrend_method?: unknown;
        detrend_window_cadences?: unknown;
        detrend_window_hours?: unknown;
        detrend_iterations?: unknown;
        period_days?: unknown;
        epoch_bjd?: unknown;
        transit_duration_hours?: unknown;
        run_bls_search?: unknown;
      };

      if (typeof body.fits_filename !== 'string' || !FILENAME_REGEX.test(body.fits_filename.trim())) {
        res.status(400).json({ error: 'Invalid FITS filename.' });
        return;
      }
      const targetFilename = body.fits_filename.trim();
      const fitsPath = findFileInsideDir(RAW_DATA_DIR, targetFilename);
      if (!fitsPath) {
        res.status(404).json({ error: `Cached FITS file ${targetFilename} not found in data/raw.` });
        return;
      }

      const channel = body.flux_channel === 'sap' ? 'sap' : 'pdcsap';
      const qMask =
        typeof body.quality_mask_mode === 'string' &&
        ['default', 'hard', 'hardest', 'none'].includes(body.quality_mask_mode)
          ? body.quality_mask_mode
          : 'default';
      const normMode =
        typeof body.normalization_mode === 'string' &&
        ['median', 'mean', 'ppm'].includes(body.normalization_mode)
          ? body.normalization_mode
          : 'median';
      const detrend =
        typeof body.detrend_method === 'string' &&
        ['savgol', 'running_median', 'none'].includes(body.detrend_method)
          ? body.detrend_method
          : 'savgol';

      const windowNum =
        typeof body.detrend_window_cadences === 'number'
          ? Math.min(1001, Math.max(11, Math.floor(body.detrend_window_cadences) | 1))
          : 101;
      const itersNum =
        typeof body.detrend_iterations === 'number'
          ? Math.min(10, Math.max(1, Math.floor(body.detrend_iterations)))
          : 3;
      const sigmaUpper =
        typeof body.sigma_upper === 'number' && Number.isFinite(body.sigma_upper)
          ? Math.min(20, Math.max(1.5, body.sigma_upper))
          : 4.5;
      const sigmaLower =
        typeof body.sigma_lower === 'number' && Number.isFinite(body.sigma_lower)
          ? Math.min(30, Math.max(2.0, body.sigma_lower))
          : 8.0;

      const args = [
        'preprocess',
        fitsPath,
        '--channel',
        channel,
        '--quality-mask',
        qMask,
        '--norm',
        normMode,
        '--sigma-upper',
        String(sigmaUpper),
        '--sigma-lower',
        String(sigmaLower),
        '--detrend',
        detrend,
        '--window',
        String(windowNum),
        '--iterations',
        String(itersNum),
        '--max-points',
        '2500',
      ];

      if (
        typeof body.detrend_window_hours === 'number' &&
        Number.isFinite(body.detrend_window_hours) &&
        body.detrend_window_hours >= 2.0 &&
        body.detrend_window_hours <= 240.0
      ) {
        args.push('--window-hours', String(body.detrend_window_hours));
      }
      if (body.protect_coherent_dips === false) {
        args.push('--no-dip-protect');
      }
      if (typeof body.period_days === 'number' && body.period_days > 0.05 && body.period_days < 2000) {
        args.push('--period', String(body.period_days));
      }
      if (typeof body.epoch_bjd === 'number' && Number.isFinite(body.epoch_bjd)) {
        args.push('--epoch', String(body.epoch_bjd));
      }
      if (
        typeof body.transit_duration_hours === 'number' &&
        body.transit_duration_hours > 0.1 &&
        body.transit_duration_hours < 72
      ) {
        args.push('--duration', String(body.transit_duration_hours));
      }
      if (body.run_bls_search === false) {
        args.push('--no-bls');
      }

      const payload = await runAcquireCli(args);
      if (payload.error) {
        res.status(422).json(payload);
        return;
      }
      res.json(payload);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Preprocessing failed' });
    }
  });

  app.get('/api/ml/report', (req: Request, res: Response) => {
    const rawRunId = typeof req.query.run_id === 'string' ? req.query.run_id.trim() : 'latest';
    if (!/^[A-Za-z0-9_-]{1,32}$/.test(rawRunId)) {
      res.status(400).json({ error: 'Invalid run_id format.' });
      return;
    }
    const runsBase = path.resolve(MONOREPO_DIR, 'ml', 'experiments', 'runs');
    const reportPath = path.resolve(runsBase, rawRunId, 'evaluation_report.json');
    if (!reportPath.startsWith(runsBase + path.sep) || !fs.existsSync(reportPath)) {
      res.status(404).json({ error: `Evaluation report for run "${rawRunId}" not found.` });
      return;
    }
    try {
      const data = JSON.parse(fs.readFileSync(reportPath, 'utf8')) as Record<string, unknown>;
      res.json(data);
    } catch {
      res.status(500).json({ error: 'Failed to read evaluation report.' });
    }
  });

  app.post('/api/ml/run', async (req: Request, res: Response) => {
    if (process.env.NODE_ENV === 'production' && process.env.ENABLE_PUBLIC_TRAINING !== 'true') {
      res.status(403).json({
        error: 'On-demand model training is disabled in public production deployments.',
      });
      return;
    }
    try {
      const body = req.body as {
        limit_per_class?: unknown;
        max_lc_stars_per_class?: unknown;
        seed?: unknown;
        run_id?: unknown;
      };
      const seed =
        typeof body.seed === 'number' && Number.isFinite(body.seed)
          ? Math.min(10000, Math.max(0, Math.floor(body.seed)))
          : 42;
      const runId = typeof body.run_id === 'string' ? body.run_id.trim() : 'latest';
      if (!/^[A-Za-z0-9_-]{1,32}$/.test(runId)) {
        res.status(400).json({ error: 'Invalid run_id format.' });
        return;
      }

      const configPath = path.resolve(MONOREPO_DIR, 'ml', 'experiments', 'baseline_config.yaml');
      const args = [
        '-m',
        'ml.experiments.run_experiment',
        '--config',
        configPath,
        '--seed',
        String(seed),
        '--run-id',
        runId,
      ];
      if (typeof body.limit_per_class === 'number' && Number.isFinite(body.limit_per_class)) {
        const limitPerClass = Math.min(4000, Math.max(50, Math.floor(body.limit_per_class)));
        args.push('--limit-per-class', String(limitPerClass));
      }
      if (typeof body.max_lc_stars_per_class === 'number' && Number.isFinite(body.max_lc_stars_per_class)) {
        const maxLcStars = Math.min(100, Math.max(4, Math.floor(body.max_lc_stars_per_class)));
        args.push('--max-lc-stars-per-class', String(maxLcStars));
      }

      await execFileAsync(PYTHON_BIN, args, {
        cwd: MONOREPO_DIR,
        env: getPythonEnv(),
        timeout: 180_000,
        maxBuffer: 15 * 1024 * 1024,
      });

      const runsBase = path.resolve(MONOREPO_DIR, 'ml', 'experiments', 'runs');
      const reportPath = path.resolve(runsBase, runId, 'evaluation_report.json');
      if (!reportPath.startsWith(runsBase + path.sep) || !fs.existsSync(reportPath)) {
        res.status(500).json({ error: 'Experiment completed without writing evaluation report.' });
        return;
      }
      res.json(JSON.parse(fs.readFileSync(reportPath, 'utf8')) as Record<string, unknown>);
    } catch (err) {
      const timedOut = isTimeoutError(err);
      res.status(timedOut ? 504 : 500).json({
        error: timedOut ? 'ML training timed out.' : 'ML experiment execution failed.',
      });
    }
  });

  app.get('/health', async (req: Request, res: Response) => {
    try {
      const proxied = await proxyJsonToWorker(req, '/health', 20_000);
      if (proxied) {
        res.status(proxied.status_code).json({
          timestamp_utc: new Date().toISOString(),
          cached_observations_count: listCachedProvenance().length,
          ...proxied.payload,
        });
        return;
      }
      const result = await runBackendBridge('health', {}, 20_000);
      res.status(result.status_code).json({
        timestamp_utc: new Date().toISOString(),
        cached_observations_count: listCachedProvenance().length,
        ...result.payload,
      });
    } catch (err) {
      const timedOut = isTimeoutError(err);
      res.status(timedOut ? 504 : 500).json({
        error: {
          code: timedOut ? 'REQUEST_TIMEOUT' : 'INTERNAL_SERVER_ERROR',
          message: timedOut ? 'Health check timed out.' : 'Health check failed.',
        },
      });
    }
  });

  app.get('/api/targets/search', async (req: Request, res: Response) => {
    try {
      const proxied = await proxyJsonToWorker(req, req.originalUrl, 45_000);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
      const q = typeof req.query.q === 'string' ? req.query.q : '';
      const limit = typeof req.query.limit === 'string' ? Number(req.query.limit) : 20;
      const result = await runBackendBridge('search_targets', {
        q,
        limit: Number.isFinite(limit) ? limit : 20,
      }, 45_000);
      res.status(result.status_code).json(result.payload);
    } catch (err) {
      const status = isTimeoutError(err) ? 504 : 400;
      res.status(status).json({
        error: {
          code: isTimeoutError(err) ? 'REQUEST_TIMEOUT' : 'TARGET_SEARCH_ERROR',
          message: err instanceof Error ? err.message : 'Target search failed',
        },
      });
    }
  });

  app.get('/api/targets/:targetId', async (req: Request, res: Response) => {
    try {
      const rawTarget = String(req.params.targetId ?? '');
      try {
        validateTarget(rawTarget);
      } catch (valErr) {
        res.status(400).json({
          error: {
            code: 'INVALID_TARGET_IDENTIFIER',
            message: valErr instanceof Error ? valErr.message : 'Invalid target identifier',
          },
        });
        return;
      }

      const proxied = await proxyJsonToWorker(req, req.originalUrl, 60_000);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
      const includeProducts = req.query.include_products !== 'false';
      const result = await runBackendBridge('get_target', {
        target_id: rawTarget,
        include_products: includeProducts,
      }, 60_000);
      res.status(result.status_code).json(result.payload);
    } catch (err) {
      const status = isTimeoutError(err) ? 504 : 400;
      res.status(status).json({
        error: {
          code: isTimeoutError(err) ? 'REQUEST_TIMEOUT' : 'TARGET_FETCH_ERROR',
          message: err instanceof Error ? err.message : 'Target fetch failed',
        },
      });
    }
  });

  app.get('/api/lightcurves/:targetId', async (req: Request, res: Response) => {
    try {
      const proxied = await proxyJsonToWorker(req, req.originalUrl, 90_000);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
      const mission = typeof req.query.mission === 'string' && ALLOWED_MISSIONS.has(req.query.mission) ? req.query.mission : 'Kepler';
      const cadence = typeof req.query.cadence === 'string' && ALLOWED_CADENCES.has(req.query.cadence) ? req.query.cadence : 'long';
      const maxPoints = typeof req.query.max_points === 'string' ? Number(req.query.max_points) : 2500;
      const productFilename = typeof req.query.product_filename === 'string' && FILENAME_REGEX.test(req.query.product_filename) ? req.query.product_filename : null;
      const result = await runBackendBridge('get_lightcurve', {
        target_id: req.params.targetId,
        mission,
        cadence,
        product_filename: productFilename,
        max_points: Number.isFinite(maxPoints) ? maxPoints : 2500,
        force_refresh: req.query.force_refresh === 'true',
      }, 90_000);
      res.status(result.status_code).json(result.payload);
    } catch (err) {
      const status = isTimeoutError(err) ? 504 : 400;
      res.status(status).json({
        error: {
          code: isTimeoutError(err) ? 'REQUEST_TIMEOUT' : 'LIGHTCURVE_ERROR',
          message: err instanceof Error ? err.message : 'Light curve fetch failed',
        },
      });
    }
  });

  app.post('/api/detection/analyze', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const targetId = validateTarget(body.target_id);
      const payload = { ...body, target_id: targetId };

      const proxied = await proxyJsonToWorker(req, '/api/detection/analyze', 120_000, payload);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }

      const asyncMode = body.async_mode !== false;
      if (!asyncMode) {
        const result = await runBackendBridge('analyze_detection', { ...payload, async_mode: false }, 120_000);
        res.status(result.status_code).json(result.payload);
        return;
      }

      const jobId = crypto.randomBytes(8).toString('hex');
      const now = new Date().toISOString();
      const entry: AsyncJobEntry = {
        job_id: jobId,
        job_type: 'transit_detection_analysis',
        target: targetId,
        status: 'queued',
        created_at_utc: now,
        updated_at_utc: now,
        progress_stage: 'queued',
        progress_percent: 0,
        progress_detail: 'Queued detection analysis job',
        result: null,
        error: null,
        error_code: null,
        error_status_code: null,
        metadata: {
          mission: typeof body.mission === 'string' ? body.mission : 'Kepler',
          cadence: typeof body.cadence === 'string' ? body.cadence : 'long',
        },
      };
      detectionJobs.set(jobId, entry);
      if (detectionJobs.size > 128) {
        const firstKey = detectionJobs.keys().next().value;
        if (firstKey) detectionJobs.delete(firstKey);
      }

      void (async () => {
        entry.status = 'running';
        entry.progress_stage = 'initializing';
        entry.progress_percent = 5;
        entry.progress_detail = 'Starting acquisition & preprocessing worker';
        entry.updated_at_utc = new Date().toISOString();
        try {
          const out = await runBackendBridge(
            'analyze_detection',
            { ...payload, async_mode: false },
            120_000,
            (ev) => {
              entry.progress_stage = ev.stage;
              if (Number.isFinite(ev.percent)) {
                entry.progress_percent = Math.max(0, Math.min(100, Math.round(ev.percent)));
              }
              if (ev.detail) {
                entry.progress_detail = ev.detail;
              }
              entry.updated_at_utc = new Date().toISOString();
            },
          );
          if (out.status_code >= 400) {
            const parsedErr = extractBridgeError(out.payload);
            entry.status = 'failed';
            entry.progress_stage = 'failed';
            entry.progress_detail = parsedErr.message;
            entry.error = parsedErr.message;
            entry.error_code = parsedErr.code;
            entry.error_status_code = out.status_code;
          } else {
            entry.status = 'completed';
            entry.progress_stage = 'completed';
            entry.progress_percent = 100;
            entry.progress_detail = 'Analysis and ML classification complete';
            entry.result = out.payload;
          }
        } catch (err) {
          const timedOut = isTimeoutError(err);
          entry.status = 'failed';
          entry.progress_stage = 'failed';
          entry.error = err instanceof Error ? err.message : 'Background analysis failed';
          entry.error_code = timedOut ? 'REQUEST_TIMEOUT' : 'ANALYSIS_JOB_FAILED';
          entry.error_status_code = timedOut ? 504 : 500;
          entry.progress_detail = entry.error;
        }
        entry.updated_at_utc = new Date().toISOString();
      })();

      res.status(202).json({
        job_id: jobId,
        status: entry.status,
        target: entry.target,
        status_url: `/api/detection/jobs/${jobId}`,
        progress_stage: entry.progress_stage,
        progress_percent: entry.progress_percent,
        progress_detail: entry.progress_detail,
        created_at_utc: entry.created_at_utc,
      });
    } catch (err) {
      const status = isTimeoutError(err) ? 504 : 400;
      res.status(status).json({
        error: {
          code: isTimeoutError(err) ? 'REQUEST_TIMEOUT' : 'INVALID_DETECTION_REQUEST',
          message: err instanceof Error ? err.message : 'Detection request failed',
        },
      });
    }
  });

  app.get('/api/detection/jobs/:jobId', async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId ?? '');
    if (!/^[a-f0-9]{8,32}$/.test(jobId)) {
      res.status(400).json({ error: { code: 'INVALID_JOB_ID', message: 'Invalid detection job ID.' } });
      return;
    }
    const localJob = detectionJobs.get(jobId);
    if (localJob) {
      res.json(localJob);
      return;
    }
    try {
      const proxied = await proxyJsonToWorker(req, req.originalUrl, 15_000);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
    } catch (err) {
      const timedOut = isTimeoutError(err);
      res.status(timedOut ? 504 : 500).json({
        error: {
          code: timedOut ? 'REQUEST_TIMEOUT' : 'JOB_STATUS_ERROR',
          message: err instanceof Error ? err.message : 'Failed to fetch job status.',
        },
      });
      return;
    }
    res.status(404).json({ error: { code: 'JOB_NOT_FOUND', message: `Detection job "${jobId}" not found.` } });
  });

  app.get('/api/candidates', async (req: Request, res: Response) => {
    try {
      const proxied = await proxyJsonToWorker(req, req.originalUrl, 45_000);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
      const disposition = typeof req.query.disposition === 'string' ? req.query.disposition : 'ALL';
      const minSnr = typeof req.query.min_snr === 'string' && req.query.min_snr !== '' ? Number(req.query.min_snr) : null;
      const maxPeriod = typeof req.query.max_period === 'string' && req.query.max_period !== '' ? Number(req.query.max_period) : null;
      const limit = typeof req.query.limit === 'string' ? Number(req.query.limit) : 50;
      const offset = typeof req.query.offset === 'string' ? Number(req.query.offset) : 0;
      const result = await runBackendBridge('list_candidates', {
        disposition,
        min_snr: minSnr !== null && Number.isFinite(minSnr) ? minSnr : null,
        max_period: maxPeriod !== null && Number.isFinite(maxPeriod) ? maxPeriod : null,
        limit: Number.isFinite(limit) ? limit : 50,
        offset: Number.isFinite(offset) ? offset : 0,
      }, 45_000);
      res.status(result.status_code).json(result.payload);
    } catch (err) {
      const timedOut = isTimeoutError(err);
      res.status(timedOut ? 504 : 500).json({
        error: {
          code: timedOut ? 'REQUEST_TIMEOUT' : 'CANDIDATES_ERROR',
          message: timedOut ? 'Candidate query timed out.' : 'Failed to list KOI candidates.',
        },
      });
    }
  });

  app.get('/api/models', async (req: Request, res: Response) => {
    try {
      const proxied = await proxyJsonToWorker(req, req.originalUrl, 30_000);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
      const runId = typeof req.query.run_id === 'string' ? req.query.run_id : 'latest';
      const result = await runBackendBridge('list_models', { run_id: runId }, 30_000);
      res.status(result.status_code).json(result.payload);
    } catch (err) {
      const timedOut = isTimeoutError(err);
      res.status(timedOut ? 504 : 500).json({
        error: {
          code: timedOut ? 'REQUEST_TIMEOUT' : 'MODELS_ERROR',
          message: timedOut ? 'Model listing timed out.' : 'Failed to list models.',
        },
      });
    }
  });

  app.post('/api/predictions', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const proxied = await proxyJsonToWorker(req, '/api/predictions', 90_000, body);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
      const result = await runBackendBridge('predict', body, 90_000);
      res.status(result.status_code).json(result.payload);
    } catch (err) {
      const status = isTimeoutError(err) ? 504 : 400;
      res.status(status).json({
        error: {
          code: isTimeoutError(err) ? 'REQUEST_TIMEOUT' : 'PREDICTION_ERROR',
          message: err instanceof Error ? err.message : 'Prediction failed',
        },
      });
    }
  });

  app.get('/api/experiments', async (req: Request, res: Response) => {
    try {
      const proxied = await proxyJsonToWorker(req, req.originalUrl, 30_000);
      if (proxied) {
        res.status(proxied.status_code).json(proxied.payload);
        return;
      }
      const runId = typeof req.query.run_id === 'string' ? req.query.run_id : null;
      const result = await runBackendBridge('list_experiments', { run_id: runId }, 30_000);
      res.status(result.status_code).json(result.payload);
    } catch (err) {
      const timedOut = isTimeoutError(err);
      res.status(timedOut ? 504 : 500).json({
        error: {
          code: timedOut ? 'REQUEST_TIMEOUT' : 'EXPERIMENTS_ERROR',
          message: timedOut ? 'Experiment report request timed out.' : 'Failed to load experiments.',
        },
      });
    }
  });

  const httpServer = http.createServer(app);

  if (process.env.NODE_ENV !== 'production') {
    const vitePromise = import('vite').then(({ createServer: createViteServer }) =>
      createViteServer({
        server: {
          middlewareMode: true,
          hmr: process.env.DISABLE_HMR === 'true' ? false : { server: httpServer },
        },
        appType: 'spa',
      }),
    );

    vitePromise.catch((err) => {
      console.error('Failed to initialize Vite dev middleware:', err);
    });

    app.use((req: Request, res: Response, next: NextFunction) => {
      void vitePromise
        .then((vite) => {
          vite.middlewares(req, res, next);
        })
        .catch(next);
    });
  } else {
    const distDir = path.resolve(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const shutdown = () => {
    fastApiWorker.stop();
    httpServer.close(() => {
      process.exit(0);
    });
  };
  process.once('SIGTERM', shutdown);
  process.once('SIGINT', shutdown);
  process.once('exit', () => fastApiWorker.stop());

  const PORT = Number(process.env.PORT) || 3000;
  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`EXO-SCAN Workbench server running at http://0.0.0.0:${PORT} (python=${PYTHON_BIN})`);
  });
}

void createServer();
