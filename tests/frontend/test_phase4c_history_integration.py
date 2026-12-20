"""
Automated verification of frontend/dist/app.bundle.js and src/api/xriskApi.js for Phase 4C:
Frontend History Integration & Synchronization.
"""
from pathlib import Path
import re
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = REPO_ROOT / "frontend" / "dist" / "app.bundle.js"
API_PATH = REPO_ROOT / "frontend" / "src" / "api" / "xriskApi.js"
CSS_PATH = REPO_ROOT / "frontend" / "src" / "styles" / "index.css"


@pytest.fixture(scope="module")
def bundle_text():
    assert BUNDLE_PATH.exists(), f"app.bundle.js not found at {BUNDLE_PATH}"
    return BUNDLE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def api_text():
    assert API_PATH.exists(), f"xriskApi.js not found at {API_PATH}"
    return API_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def css_text():
    assert CSS_PATH.exists(), f"index.css not found at {CSS_PATH}"
    return CSS_PATH.read_text(encoding="utf-8")


def test_api_client_has_history_endpoints(api_text):
    assert "export async function fetchPredictionHistory" in api_text
    assert "export async function fetchPredictionHistoryRecord" in api_text
    assert "export async function deletePredictionHistoryRecord" in api_text
    assert "export async function clearPredictionHistory" in api_text
    assert "/predictions/history" in api_text


def test_bundle_imports_and_calls_history_api(bundle_text):
    assert "fetchPredictionHistory" in bundle_text
    assert "fetchPredictionHistoryRecord" in bundle_text
    assert "deletePredictionHistoryRecord" in bundle_text
    assert "clearPredictionHistory" in bundle_text
    assert "loadHistoryFromServer" in bundle_text


def test_bundle_distinguishes_server_persisted_from_offline_fallback(bundle_text):
    assert "xr-badge-server" in bundle_text
    assert "xr-badge-offline" in bundle_text
    assert "MongoDB Synchronized" in bundle_text
    assert "Local Offline Fallback" in bundle_text
    assert "xr-persisted-pill" in bundle_text


def test_bundle_user_scoped_authenticated_history_notice(bundle_text):
    assert "xr-history-notice-banner" in bundle_text
    assert "User-Scoped Authenticated Prediction History" in bundle_text
    assert "authenticated" in bundle_text.lower()


def test_bundle_pagination_and_sector_filter(bundle_text):
    assert "xr-history-sector-select" in bundle_text
    assert "xr-pagination-wrap" in bundle_text
    assert "xr-history-prev-btn" in bundle_text
    assert "xr-history-next-btn" in bundle_text


def test_bundle_confirmation_modal_and_deletion(bundle_text):
    assert "renderHistoryConfirmationModal" in bundle_text
    assert "Confirm History Deletion" in bundle_text
    assert "xr-cancel-delete-btn" in bundle_text
    assert "xr-confirm-delete-btn" in bundle_text
    assert "data-delete-history-id" in bundle_text
    assert "handleConfirmDelete" in bundle_text


def test_bundle_restore_to_explainability_studio(bundle_text):
    assert "data-restore-history-id" in bundle_text
    assert "handleRestoreHistory" in bundle_text
    assert "reconstructResultFromHistoryRecord" in bundle_text
    assert 'state.activeView = "explainability"' in bundle_text


def test_bundle_deduplication_and_safe_storage(bundle_text):
    assert "console.warn" in bundle_text
    # Deduplication in recordRunInHistory
    assert "prediction_id" in bundle_text


def test_css_has_charcoal_crimson_history_tokens(css_text):
    assert ".xr-history-card" in css_text
    assert ".xr-history-notice-banner" in css_text
    assert ".xr-history-toolbar" in css_text
    assert ".xr-history-status-badge" in css_text
    assert ".xr-badge-server" in css_text
    assert ".xr-badge-offline" in css_text
    assert ".xr-pagination-wrap" in css_text
    assert ".xr-modal-overlay" in css_text
    assert ".xr-modal-card" in css_text
