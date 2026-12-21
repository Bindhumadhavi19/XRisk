"""
Production Readiness & Cross-Origin Deployment Verification Suite.

Verifies:
1. GitHub Actions workflow points to Railway (`https://xrisk-production.up.railway.app/api/v1`)
   and stages the complete XRisk application under `/XRisk/` without Render or localhost URLs.
2. `build_dist.py --pages-dir` builds a self-contained static artifact with relative imports,
   `/XRisk/assets/...` paths, `404.html` SPA fallback, `.nojekyll`, and injected API base URL.
3. `xriskApi.js` routes `*.github.io` origins to Railway rather than `origin/api/v1`.
4. `app.bundle.js` enforces protected view guards, restores view on refresh when authenticated,
   and clears session state on logout / 401 expiration.
5. Backend Waitress production entrypoint binds `0.0.0.0`, trims CORS trailing slashes, and wraps
   production apps in `ProxyFix` for multi-user IP rate-limit isolation behind Railway.
"""

import os
from pathlib import Path
import sys
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import build_dist  # noqa: E402
from app import create_app  # noqa: E402
from app.config import ProductionConfig, _read_cors_origins  # noqa: E402


def test_deploy_workflow_uses_railway_and_python_pages_stage():
    workflow = (REPO_ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    assert "VITE_API_BASE_URL: https://xrisk-production.up.railway.app/api/v1" in workflow
    assert "onrender.com" not in workflow
    assert "npm run build" not in workflow
    assert "frontend/build_dist.py --pages-dir frontend/pages_dist --base-path /XRisk/" in workflow
    assert "build_dist.py --pages-dir frontend/pages_dist --base-path /XRisk/" in workflow
    assert "actions/upload-pages-artifact@v3" in workflow
    assert "path: frontend/pages_dist" in workflow


def test_build_dist_stages_github_pages_artifact(tmp_path):
    pages_dir = tmp_path / "pages_dist"
    with patch.dict(
        os.environ,
        {"XRISK_PUBLIC_API_BASE_URL": "https://xrisk-production.up.railway.app/api/v1"},
    ):
        digest = build_dist.build_and_verify(pages_dir=pages_dir, base_path="/XRisk/")

    assert len(digest) == 10
    index_html = (pages_dir / "index.html").read_text(encoding="utf-8")
    fallback_html = (pages_dir / "404.html").read_text(encoding="utf-8")
    assert index_html == fallback_html
    assert '<base href="/XRisk/" />' in index_html
    assert "https://xrisk-production.up.railway.app/api/v1" in index_html
    assert f"./src/styles/index.css?v={digest}" in index_html
    assert f"./dist/app.bundle.js?v={digest}" in index_html
    assert "127.0.0.1" not in index_html
    assert (pages_dir / ".nojekyll").is_file()
    assert (pages_dir / "assets" / "assistants" / "aoi.jpg").is_file()
    assert (pages_dir / "assets" / "sectors" / "healthcare.jpg").is_file()

    staged_bundle = (pages_dir / "dist" / "app.bundle.js").read_text(encoding="utf-8")
    assert 'from "../src/api/xriskApi.js"' in staged_bundle
    assert 'from "../src/utils/riskCharts.js"' in staged_bundle
    assert '"/XRisk/assets/assistants/aoi.jpg"' in staged_bundle
    assert 'from "/src/' not in staged_bundle


def test_api_client_github_pages_fallback_and_auth_refresh_guards():
    api_text = (FRONTEND_DIR / "src" / "api" / "xriskApi.js").read_text(encoding="utf-8")
    assert 'https://xrisk-production.up.railway.app/api/v1' in api_text
    assert 'host.endsWith("github.io")' in api_text

    bundle_text = (FRONTEND_DIR / "dist" / "app.bundle.js").read_text(encoding="utf-8")
    assert "ACTIVE_VIEW_SESSION_KEY" in bundle_text
    assert "persistActiveViewSession" in bundle_text
    assert "readActiveViewSession" in bundle_text
    assert "clearActiveViewSession" in bundle_text
    assert "PROTECTED_VIEWS" in bundle_text
    assert "xr-landing-logout-btn" in bundle_text


def test_backend_railway_binding_proxyfix_and_cors_normalization():
    run_prod_text = (BACKEND_DIR / "run_prod.py").read_text(encoding="utf-8")
    assert 'os.environ.get("HOST", "0.0.0.0")' in run_prod_text

    with patch.dict(
        os.environ,
        {"CORS_ORIGINS": "https://bindhumadhavi19.github.io/ , http://127.0.0.1:5173/"},
    ):
        cleaned = _read_cors_origins("")
        assert cleaned == ["https://bindhumadhavi19.github.io", "http://127.0.0.1:5173"]

    with (
        patch.object(ProductionConfig, "SECRET_KEY", "s" * 40),
        patch.object(ProductionConfig, "JWT_SECRET_KEY", "j" * 40),
        patch.object(ProductionConfig, "CORS_ORIGINS", ["https://bindhumadhavi19.github.io"]),
    ):
        prod_app = create_app("production")
        assert prod_app.wsgi_app.__class__.__name__ == "ProxyFix"


def test_backend_builtin_datasets_fallback_when_repo_root_storage_absent(tmp_path):
    from app.ml import library as ml_library

    builtin_dir = BACKEND_DIR / "storage" / "datasets"
    csv_files = sorted(p.name for p in builtin_dir.glob("*.csv"))
    assert len(csv_files) == 12

    missing_repo_dir = tmp_path / "absent_repo_storage" / "datasets"
    with (
        patch.object(ml_library, "_DEFAULT_REPO_DATASETS_DIR", missing_repo_dir),
        patch.object(ml_library, "_DATASETS_DIR", missing_repo_dir),
    ):
        for entry in ml_library.DATASET_CATALOG_DEFINITIONS:
            _, headers, rows = ml_library._read_dataset_file(entry)
            assert len(headers) >= 2
            assert len(rows) >= 20
        imported_dir = ml_library._get_imported_dir()
        assert imported_dir == ml_library._BUILTIN_DATASETS_DIR / "imported"


def test_gitignore_allows_active_bundle_and_backend_builtin_datasets():
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "!frontend/dist/app.bundle.js" in gitignore_text
    assert "frontend/pages_dist/" in gitignore_text


