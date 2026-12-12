import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKSPACE_ROOT = path.resolve(__dirname, '../../..');
const SEED_PATH = path.join(WORKSPACE_ROOT, 'exo-scan', 'data', 'targets_seed.json');

async function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 3219;
      srv.close(() => resolve(port));
    });
  });
}

async function waitForHealth(baseUrl, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.ok) {
        return await res.json();
      }
    } catch {
    }
    await new Promise((r) => setTimeout(r, 300));
  }
  throw new Error('Server did not become healthy within timeout');
}

async function main() {
  const port = await getFreePort();
  const BASE_URL = `http://127.0.0.1:${port}`;
  const tmpDataDir = await fs.mkdtemp(path.join(os.tmpdir(), 'exoscan-e2e-'));
  await fs.mkdir(path.join(tmpDataDir, 'raw'), { recursive: true });
  await fs.mkdir(path.join(tmpDataDir, 'processed'), { recursive: true });
  await fs.copyFile(SEED_PATH, path.join(tmpDataDir, 'targets_seed.json'));

  const serverProc = spawn('node', [path.join(WORKSPACE_ROOT, 'node_modules', '.bin', 'tsx'), 'server.ts'], {
    cwd: WORKSPACE_ROOT,
    detached: true,
    env: {
      ...process.env,
      NODE_ENV: 'production',
      PORT: String(port),
      EXO_SCAN_DATA_DIR: tmpDataDir,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let serverStderr = '';
  serverProc.stderr.on('data', (chunk) => {
    serverStderr += chunk.toString();
  });

  try {
    console.log(`[E2E] 1. Checking /health on isolated server (port ${port})...`);
    const health = await waitForHealth(BASE_URL);
    assert.equal(health.status, 'ok');
    assert.equal(health.ml_artifacts_ready, true, 'ML artifacts must be trained and ready');
    assert.ok(health.available_models.includes('random_forest'));
    assert.ok(health.available_models.includes('cnn_1d'));

    console.log('[E2E] 2. Searching NASA catalog for Kepler-10...');
    const searchRes = await fetch(`${BASE_URL}/api/targets/search?q=Kepler-10&limit=5`);
    assert.equal(searchRes.status, 200);
    const searchJson = await searchRes.json();
    assert.ok(searchJson.count >= 1);
    assert.equal(searchJson.results[0].kic_id, 11904151);

    console.log('[E2E] 3. Fetching target profile & MAST observations...');
    const detailRes = await fetch(`${BASE_URL}/api/targets/Kepler-10?include_products=true`);
    assert.equal(detailRes.status, 200);
    const detailJson = await detailRes.json();
    assert.equal(detailJson.target.canonical_name, 'Kepler-10');
    assert.equal(detailJson.observations_error, null);
    assert.ok(detailJson.products.length > 0, 'Expected MAST FITS light-curve products');

    console.log('[E2E] 4. Submitting asynchronous detection analysis (Download -> Preprocess -> BLS -> ML)...');
    const submitRes = await fetch(`${BASE_URL}/api/detection/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        target_id: 'Kepler-10',
        mission: 'Kepler',
        cadence: 'long',
        run_bls_search: true,
        ml_model_name: 'random_forest',
        ml_run_id: 'latest',
        async_mode: true,
      }),
    });
    assert.equal(submitRes.status, 202);
    const jobSubmit = await submitRes.json();
    assert.ok(jobSubmit.job_id);

    let polled = null;
    const seenPercents = new Set();
    for (let i = 0; i < 120; i += 1) {
      await new Promise((r) => setTimeout(r, 750));
      const jobRes = await fetch(`${BASE_URL}/api/detection/jobs/${jobSubmit.job_id}`);
      assert.equal(jobRes.status, 200);
      polled = await jobRes.json();
      if (typeof polled.progress_percent === 'number') {
        seenPercents.add(polled.progress_percent);
      }
      if (polled.status === 'completed' || polled.status === 'failed') {
        break;
      }
    }

    assert.ok(polled, 'Expected polled job status');
    assert.equal(polled.status, 'completed', `Job failed: ${polled.error}`);
    assert.equal(polled.progress_percent, 100);
    assert.ok(seenPercents.size >= 1);

    const payload = polled.result;
    assert.ok(payload.preprocessing.processed_time.length > 100);
    assert.ok(payload.preprocessing.step_logs.length >= 6);
    assert.ok(payload.preprocessing.transit_inspection);
    assert.ok(payload.preprocessing.transit_inspection.period_days > 0);
    assert.ok(payload.preprocessing.transit_inspection.bls_periodogram.periods_days.length > 0);
    assert.equal(payload.cnn_lightcurve_channels.length, 3);
    assert.equal(payload.cnn_lightcurve_channels[0].length, 64);

    assert.equal(payload.ml_classification.status, 'completed');
    assert.ok(payload.ml_classification.tabular_prediction);
    assert.ok(payload.ml_classification.cnn_prediction);
    assert.ok(payload.ml_classification.tabular_prediction.uncertainty);
    assert.equal(
      payload.ml_classification.tabular_prediction.uncertainty.preprocessing_parity_verified,
      true,
    );
    assert.ok(payload.ml_classification.consensus);

    console.log('[E2E] 5. Verifying /api/predictions with extracted observables & 1D-CNN views...');
    const predRes = await fetch(`${BASE_URL}/api/predictions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model_name: 'random_forest',
        run_id: 'latest',
        target_id: 'Kepler-10',
        features: payload.ml_classification.extracted_features,
      }),
    });
    assert.equal(predRes.status, 200);
    const predJson = await predRes.json();
    assert.equal(predJson.is_calibrated_probability, false);
    assert.ok(predJson.uncertainty);
    assert.ok(['high', 'moderate', 'low'].includes(predJson.uncertainty.confidence_tier));

    console.log('[E2E] 6. Verifying honest failure paths (invalid input, missing target, missing artifacts)...');
    const badIdRes = await fetch(`${BASE_URL}/api/targets/${encodeURIComponent("Kepler-10'; DROP")}`);
    assert.equal(badIdRes.status, 400);

    const notFoundRes = await fetch(`${BASE_URL}/api/targets/EXO_SCAN_NONEXISTENT_99999`);
    assert.equal(notFoundRes.status, 404);

    const badCnnRes = await fetch(`${BASE_URL}/api/predictions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model_name: 'cnn_1d',
        run_id: 'latest',
        lightcurve_channels: [[0, 1], [0, 1]],
      }),
    });
    assert.equal(badCnnRes.status, 422);

    const missingRunJobRes = await fetch(`${BASE_URL}/api/detection/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        target_id: 'Kepler-10',
        run_bls_search: false,
        period_days: 0.8374907,
        ml_run_id: 'nonexistent_run_xyz',
        async_mode: false,
      }),
    });
    assert.equal(missingRunJobRes.status, 200);
    const missingRunJson = await missingRunJobRes.json();
    assert.equal(missingRunJson.ml_classification.status, 'unavailable');
    assert.equal(missingRunJson.ml_classification.tabular_prediction, null);
    assert.equal(missingRunJson.ml_classification.cnn_prediction, null);

    console.log('[E2E] ALL END-TO-END WORKFLOW & FAILURE ASSERTIONS PASSED.');
  } catch (err) {
    console.error('[E2E] FAILED:', err);
    if (serverStderr) {
      console.error('[E2E] Server stderr:\n', serverStderr);
    }
    process.exitCode = 1;
  } finally {
    try {
      if (serverProc.pid) {
        process.kill(-serverProc.pid, 'SIGTERM');
      }
    } catch {
      serverProc.kill('SIGTERM');
    }
    await fs.rm(tmpDataDir, { recursive: true, force: true });
  }
}

await main();
process.exit(process.exitCode ?? 0);
