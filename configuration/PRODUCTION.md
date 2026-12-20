# XRisk Production Deployment Guide (Windows / Waitress + Static Frontend)

## 1. Environment Variables

Copy `.env.example` to `.env` and supply production-grade values before starting the backend:

- `FLASK_ENV=production`
- `SECRET_KEY`: Random string `>= 32` characters (`python -c "import secrets; print(secrets.token_urlsafe(48))"`)
- `JWT_SECRET_KEY`: Distinct random string `>= 32` characters (must differ from `SECRET_KEY`)
- `JWT_ACCESS_TOKEN_EXPIRES_MINUTES`: Token lifetime in minutes (default `60`)
- `CORS_ORIGINS`: Explicit comma-separated `http(s)://` origin allowlist (e.g., `https://xrisk.example.com`). Wildcards (`*`, `*.example.com`) and `"null"` are rejected at startup in production.
- `MONGO_URI`: Authenticated MongoDB connection string with TLS enabled (e.g., `mongodb+srv://<user>:<password>@<cluster-host>/xrisk_prod?retryWrites=true&w=majority&tls=true`).
- `MONGO_DB_NAME`: Production database name (e.g., `xrisk_prod`).
- `MONGO_REQUIRE_AUTH_AND_TLS=true`: Enforces fail-fast startup rejection if `MONGO_URI` lacks credentials or TLS (`tls=true` / `mongodb+srv://` / `MONGO_TLS=true`).
- Optional custom MongoDB TLS certificate paths: `MONGO_TLS=true`, `MONGO_TLS_CA_FILE`, `MONGO_TLS_CERT_KEY_FILE`.
- `MAX_CSV_ROWS=10000` and `MAX_CSV_COLUMNS=200` (enforced across file uploads, JSON `csv_text`, and remote URL imports).

## 2. Rate Limiting & Redis Scaling Requirements

XRisk enforces endpoint rate limits (`RATELIMIT_AUTH`, `RATELIMIT_PREDICT`, `RATELIMIT_DATASETS`, `RATELIMIT_DEFAULT`) via `Flask-Limiter`.

- **Single Waitress Process (1 instance):** `RATELIMIT_STORAGE_URI=memory://` works out of the box across Waitress worker threads inside the same process.
- **Multi-Worker / Multi-Instance Scaling (Required for HA):** In-memory counters are not shared across separate processes or containers. When scaling horizontally or running multiple backend processes behind a load balancer:
  1. Install the Redis client package in `backend/.venv`: `pip install "redis>=5.0,<6.0"` (or `pip install "limits[redis]"`).
  2. Provision a password-protected Redis instance (prefer TLS `rediss://`).
  3. Set `RATELIMIT_STORAGE_URI=redis://:<password>@<redis-host>:6379/0` (or `rediss://:<password>@<redis-host>:6380/0`).

## 3. Backend Production Startup (Windows Waitress)

Development workflow (`python backend/run.py`) remains unchanged for local development.  
For production on Windows, launch Waitress behind a TLS reverse proxy (Nginx / IIS / Caddy):

```powershell
$env:FLASK_ENV="production"
.\backend\.venv\Scripts\python.exe backend/run_prod.py
```

`backend/run_prod.py` calls `create_app("production")`, which fails fast if `DEBUG=True`, secrets are weak/identical, `CORS_ORIGINS` allows wildcards, certificate paths are invalid, or `MONGO_REQUIRE_AUTH_AND_TLS=true` without an authenticated TLS `MONGO_URI`.

## 4. Frontend Static Serving & API Routing

Run `build_dist.py` to verify all 12 sectors and refresh cache-busting SHA hashes in `frontend/dist/index.html`:

```powershell
.\backend\.venv\Scripts\python.exe frontend/build_dist.py
```

If hosting the API on a separate origin (not reverse-proxied under `/api/v1`), set `XRISK_PUBLIC_API_BASE_URL` (or `VITE_API_BASE_URL`) before running `build_dist.py`. Otherwise, non-local origins automatically route API requests to same-origin `<origin>/api/v1`.

Serve static assets (`frontend/dist/`, `frontend/src/api/`, `frontend/src/utils/`, `frontend/src/styles/`, `frontend/public/assets/` mapped to `/assets/`) from a TLS-terminating web server or CDN rather than `frontend/serve.py`, proxying `/api/v1/*` to the Waitress backend (`backend/run_prod.py`).
