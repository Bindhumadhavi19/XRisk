# XRisk Frontend (`frontend/`)

Responsive XRisk web dashboard for uploading structured CSV datasets, selecting target risk columns, executing leakage-free classification/regression models against the Flask API, and inspecting evaluation metrics, global feature importances, causal disclaimers, and per-instance predictions.

## Structure

- `src/api/xriskApi.js` — API client connecting to `GET /api/v1/health` and `POST /api/v1/predictions/run` (configurable via `VITE_API_BASE_URL`, defaulting to `http://127.0.0.1:5000/api/v1`).
- `src/utils/csvParser.js` — Client-side CSV header and row-preview parser.
- `src/components/` — `HeaderBar.jsx`, `DatasetUploader.jsx`, `ResultsSummary.jsx`, `ExplainabilityPanel.jsx`, `PredictionsTable.jsx`.
- `src/App.jsx` & `src/main.jsx` — Main React application and Vite entry point.
- `dist/` & `serve.py` — Pre-built browser bundle and lightweight server (`http://127.0.0.1:5173`) so the dashboard runs immediately even on systems without Node.js installed.

## Running the Frontend

**Option A — Zero-Node Python server (recommended if Node.js is not installed):**
```powershell
.\backend\.venv\Scripts\python.exe frontend/serve.py
```

**Option B — Vite CLI (when Node.js >= 18 is installed):**
```powershell
cd frontend
npm install
npm run dev
```

## Production Static Serving

Verify asset digests before deploying static files:
```powershell
.\backend\.venv\Scripts\python.exe frontend/build_dist.py
```

Serve `frontend/` as static files behind a TLS-terminating web server or CDN (for example Nginx, Caddy, IIS, or Cloudflare Pages) rather than `frontend/serve.py` (which is for local development only):
- Serve `frontend/dist/index.html` at `/` (SPA fallback), `/dist/*`, `/src/styles/*`, `/src/api/*`, `/src/utils/*`, and `frontend/public/assets/*` under `/assets/*`.
- Proxy `/api/v1/*` on the same origin to the Waitress backend (`backend/run_prod.py`), or build with `XRISK_PUBLIC_API_BASE_URL=https://api.example.com/api/v1` (`build_dist.py`) if hosting the API on a separate origin.
