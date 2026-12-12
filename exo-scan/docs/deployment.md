# EXO-SCAN Deployment & Operations Guide

This guide covers deploying **EXO-SCAN** across **Vercel** (Next.js frontend), **Render** (FastAPI backend), and managed **PostgreSQL** with Alembic database migrations.

---

## 1. Environment Variables & Secrets Hygiene

**Never commit `.env`, `.env.local`, or `.env.production` files.** Store secrets exclusively in your hosting provider's encrypted environment settings.

### Backend (`exo-scan/backend` on Render)

| Variable | Required | Description | Example / Notes |
| --- | --- | --- | --- |
| `DATABASE_URL` | Yes (when DB enabled) | SQLAlchemy / Psycopg PostgreSQL DSN (`postgresql+psycopg://...` or `postgresql://...`; Render's `postgres://` URLs are normalized automatically) | Managed Render PostgreSQL connection string |
| `CORS_ORIGINS` | Yes | Comma-separated exact origins allowed by CORS | `https://your-app.vercel.app` (avoid `*` in production) |
| `LOG_LEVEL` | No | Structured JSON logging level | `INFO` |
| `EXO_SCAN_DATA_DIR` | No | Directory for cached FITS and processed outputs | `./data` or mounted persistent disk |
| `EXO_SCAN_CACHE_TTL_HOURS` | No | Local FITS cache TTL | `720` |
| `EXO_SCAN_MAX_FILE_SIZE_MB` | No | Per-product download safety limit | `15` |
| `EXO_SCAN_HTTP_TIMEOUT_SEC` | No | NASA TAP / MAST HTTP timeout | `45` (direct STScI Kepler Archive failover triggers in 10s on MAST CAOM stalls) |
| `EXO_SCAN_DEFAULT_ENGINE` | No | FITS parser engine (`auto`, `astropy`, `python-fits`) | `auto` |

### Frontend (`exo-scan/frontend` on Vercel or root Vite SPA)

| Variable | Required | Description | Example |
| --- | --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | Yes (Next.js) | Public HTTPS base URL of deployed FastAPI backend (no trailing slash) | `https://exoscan-api.onrender.com` |
| `VITE_API_URL` | Yes (Vite SPA) | Public HTTPS base URL when deploying the root Vite frontend statically to Vercel | `https://exoscan-api.onrender.com` |

---

## 2. Managed PostgreSQL & Database Migrations (Alembic)

Schema definitions live in `exo-scan/backend/app/db/models.py` and versioned migrations live in `exo-scan/backend/migrations/`:

- Config: `exo-scan/backend/alembic.ini`
- Environment runner: `exo-scan/backend/migrations/env.py`
- Initial migration: `exo-scan/backend/migrations/versions/0001_initial_schema.py` (`targets`, `observations`, `transit_detections`)

### Running Migrations Locally or Against Managed PostgreSQL

```bash
export DATABASE_URL="postgresql+psycopg://<user>:<password>@<host>:5432/<dbname>"
bash exo-scan/scripts/migrate.sh
```

Or run directly:

```bash
cd exo-scan/backend
python -m alembic upgrade head
```

---

## 3. Backend Deployment (Render)

The root blueprint file `/render.yaml` provisions both a managed PostgreSQL database (`exoscan-db`) and the FastAPI web service (`exoscan-api`):

- **Root Directory**: `exo-scan`
- **Build Command**: `pip install -r backend/requirements.txt -r ml/requirements.txt`
- **Pre-Deploy Command**: `cd backend && python -m alembic upgrade head`
- **Start Command**: `cd backend && uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`

### Docker Alternative

A production container definition is provided at `exo-scan/backend/Dockerfile`. Build using `exo-scan/` as the Docker build context so `backend/`, `ml/`, and `data/targets_seed.json` are included:

```bash
cd exo-scan
docker build -f backend/Dockerfile -t exoscan-backend .
docker run -p 8000:8000 \
  -e DATABASE_URL="postgresql+psycopg://<user>:<password>@<host>:5432/<db>" \
  -e CORS_ORIGINS="https://your-app.vercel.app" \
  exoscan-backend
```

Startup lifecycle (`app/main.py` lifespan) preloads saved ML artifacts (`warmup_models("latest")`) into process memory, avoiding cold disk deserialization on the first `/api/predictions` or `/api/detection/analyze` request.

---

## 4. Frontend Deployment (Vercel)

1. Import the repository into Vercel and set **Root Directory** to `exo-scan/frontend`.
2. Vercel detects Next.js via `exo-scan/frontend/vercel.json`:
   - Install command: `npm ci`
   - Build command: `npm run build`
3. Configure `NEXT_PUBLIC_API_URL` in Vercel Environment Variables pointing to your Render backend URL (`https://<service>.onrender.com`), then redeploy.
4. Copy the resulting Vercel production domain (`https://<project>.vercel.app`) into Render's `CORS_ORIGINS` variable so browser API calls succeed without wildcard CORS.

Security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`) are enabled in both `exo-scan/frontend/next.config.ts` and `exo-scan/backend/app/main.py`.

---

## 5. Production Guardrails & Disclaimers

- **Experimental ML Warning**: Both frontend shells display NASA MAST / Exoplanet Archive attribution and an explicit notice that ML scores are experimental, uncalibrated Kepler KOI ranking metrics.
- **No Unbounded Public Training**: Training jobs (`POST /api/ml/run` in the standalone preview server) are disabled in production unless `ENABLE_PUBLIC_TRAINING=true` is explicitly configured.
- **Input & Path Safety**: FITS filenames are validated via strict allowlist regex before lookup, cache writes remain confined within `data/raw` and `data/processed`, and target queries are sanitized prior to ADQL encoding.
