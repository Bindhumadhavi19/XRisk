"""
Phase 8 frontend release-readiness tests:
- History table action container & compact 1280px layout CSS rules.
- Static production API routing (`same-origin /api/v1` fallback when hosted outside localhost).
- Asset synchronization across CSS, app bundle, App.jsx, and dist/index.html build hash.
"""

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
CSS_PATH = REPO_ROOT / "frontend" / "src" / "styles" / "index.css"
BUNDLE_PATH = REPO_ROOT / "frontend" / "dist" / "app.bundle.js"
APP_JSX_PATH = REPO_ROOT / "frontend" / "src" / "App.jsx"
API_PATH = REPO_ROOT / "frontend" / "src" / "api" / "xriskApi.js"
DIST_INDEX_PATH = REPO_ROOT / "frontend" / "dist" / "index.html"


def test_history_actions_layout_fix_synced_across_css_bundle_and_jsx():
    css = CSS_PATH.read_text(encoding="utf-8")
    bundle = BUNDLE_PATH.read_text(encoding="utf-8")
    jsx = APP_JSX_PATH.read_text(encoding="utf-8")

    assert ".xr-history-actions" in css
    assert ".xr-history-actions .xr-btn-sm" in css
    assert "xr-history-actions" in bundle
    assert "xr-history-actions" in jsx
    assert "Restore to Studio" in bundle


def test_api_client_supports_same_origin_production_routing():
    api_text = API_PATH.read_text(encoding="utf-8")
    assert "window.__XRISK_API_BASE_URL__" in api_text
    assert "${window.location.origin}/api/v1" in api_text

    # Dist index references cache-busted bundle & CSS paths cleanly
    dist_html = DIST_INDEX_PATH.read_text(encoding="utf-8")
    assert re.search(r'/src/styles/index\.css\?v=[0-9a-f]{10}', dist_html)
    assert re.search(r'/dist/app\.bundle\.js\?v=[0-9a-f]{10}', dist_html)
