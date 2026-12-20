"""
Automated frontend security, privacy, and session-lifecycle tests for Phase 7B.

Verifies:
1. Full prediction inputs and results are never persisted into localStorage in either
   `app.bundle.js` or `src/App.jsx`, and legacy history storage keys are scrubbed.
2. Only minimal non-sensitive UI preferences are saved to localStorage.
3. Auth UI (`renderAuthView`), session token helpers (`sessionStorage`), safe logout,
   and 401 unauthorized/expired-token recovery (`xrisk:unauthorized`) exist in bundle and API client.
4. `escapeHtml` escapes single quotes alongside `& < > "` and table row keys are escaped.
"""

from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = REPO_ROOT / "frontend" / "dist" / "app.bundle.js"
SRC_APP_PATH = REPO_ROOT / "frontend" / "src" / "App.jsx"
API_PATH = REPO_ROOT / "frontend" / "src" / "api" / "xriskApi.js"
CSS_PATH = REPO_ROOT / "frontend" / "src" / "styles" / "index.css"


@pytest.fixture(scope="module")
def bundle_text():
    return BUNDLE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def app_jsx_text():
    return SRC_APP_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def api_text():
    return API_PATH.read_text(encoding="utf-8")


def test_local_storage_never_stores_prediction_payloads(bundle_text, app_jsx_text):
    for text in (bundle_text, app_jsx_text):
        assert "UI_PREFS_STORAGE_KEY" in text
        assert "scrubSensitiveLocalStorage" in text
        # No prediction payload history writes to localStorage
        assert 'localStorage.setItem(\n      HISTORY_STORAGE_KEY' not in text
        assert 'localStorage.setItem(HISTORY_STORAGE_KEY' not in text
        assert "loadSavedHistory" not in text

    # Verify saveUiPrefs writes strictly non-sensitive preferences
    idx = bundle_text.index("function saveUiPrefs(")
    save_block = bundle_text[idx : idx + 600]
    assert "preferredSector" in save_block
    assert "assistantMinimized" in save_block
    assert "preferredXaiMethod" in save_block
    assert "input_features" not in save_block
    assert "result" not in save_block


def test_api_client_attaches_jwt_and_handles_401_expiration(api_text):
    assert "registerAccount" in api_text
    assert "loginAccount" in api_text
    assert "fetchCurrentUser" in api_text
    assert "logoutAccount" in api_text
    assert "sessionStorage" in api_text
    assert "Authorization: `Bearer ${token}`" in api_text
    assert "response.status === 401" in api_text
    assert "xrisk:unauthorized" in api_text
    assert "clearAuthToken()" in api_text


def test_bundle_auth_gate_logout_and_xss_escaping(bundle_text):
    assert "renderAuthView" in bundle_text
    assert "handleAuthSubmit" in bundle_text
    assert "handleLogout" in bundle_text
    assert "clearSessionWorkspaceState" in bundle_text
    assert "verifyInitialSession" in bundle_text
    assert "xrisk:unauthorized" in bundle_text
    assert "xr-logout-btn" in bundle_text
    assert "xr-auth-form" in bundle_text

    # Single-quote escaping and escaped history row attribute
    assert ".replace(/'/g, \"&#39;\")" in bundle_text
    assert '<tr key="${escapeHtml(row.id)}">' in bundle_text


def test_css_preserves_charcoal_crimson_auth_tokens():
    css_text = CSS_PATH.read_text(encoding="utf-8")
    for sel in (".xr-auth-card", ".xr-auth-tabs", ".xr-auth-tab", ".xr-auth-input", ".xr-user-pill"):
        assert sel in css_text
