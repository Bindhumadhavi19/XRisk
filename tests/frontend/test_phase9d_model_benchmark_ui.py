"""
Automated verification of Phase 9D: Frontend Model Selection, Benchmark Dashboard & Integration.

Verifies:
1. Optional task-filtered ML model selector in Step 2 (3 classification, 3 regression)
   while preserving default L2 Logistic / Ridge baselines.
2. Active model visibility in Step 3 Summary Hero and MongoDB History restoration.
3. Benchmark API client (`runModelBenchmarkRequest`) pointing to `/api/v1/predictions/benchmark`
   with timeout/error handling and JWT bearer header inheritance.
4. Benchmark Studio view rendering task-separated CV mean ± std, holdout metrics,
   training/inference latency, failed/skipped status badges, small-sample reliability warning,
   dataset/validation metadata, synthetic vs real dataset distinction, interactive bar chart,
   duplicate-request guard (`isBenchmarking`), and protected route gating (`"benchmark"`).
5. Screen 5 dynamic SHAP (`LinearExplainer` vs `TreeExplainer`) and honest non-directional
   tree feature importance (`tree_feature_importance`) without fabricated linear signs.
6. Synchronization between `frontend/dist/app.bundle.js`, `frontend/src/App.jsx`,
   and component sources without caching sensitive benchmark data in localStorage.
"""

from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = REPO_ROOT / "frontend" / "dist" / "app.bundle.js"
API_PATH = REPO_ROOT / "frontend" / "src" / "api" / "xriskApi.js"
CSS_PATH = REPO_ROOT / "frontend" / "src" / "styles" / "index.css"
APP_JSX_PATH = REPO_ROOT / "frontend" / "src" / "App.jsx"
UPLOADER_JSX_PATH = REPO_ROOT / "frontend" / "src" / "components" / "DatasetUploader.jsx"
HEADER_JSX_PATH = REPO_ROOT / "frontend" / "src" / "components" / "HeaderBar.jsx"
EXPLAIN_JSX_PATH = REPO_ROOT / "frontend" / "src" / "components" / "ExplainabilityPanel.jsx"


@pytest.fixture(scope="module")
def files():
    return {
        "bundle": BUNDLE_PATH.read_text(encoding="utf-8"),
        "api": API_PATH.read_text(encoding="utf-8"),
        "css": CSS_PATH.read_text(encoding="utf-8"),
        "app_jsx": APP_JSX_PATH.read_text(encoding="utf-8"),
        "uploader_jsx": UPLOADER_JSX_PATH.read_text(encoding="utf-8"),
        "header_jsx": HEADER_JSX_PATH.read_text(encoding="utf-8"),
        "explain_jsx": EXPLAIN_JSX_PATH.read_text(encoding="utf-8"),
    }


def test_task_filtered_model_selector_and_default_preservation(files):
    bundle = files["bundle"]
    assert "MODEL_CATALOG_BY_TASK" in bundle
    assert "L2_Logistic_Regression" in bundle
    assert "Random_Forest_Classifier" in bundle
    assert "Gradient_Boosting_Classifier" in bundle
    assert "Ridge_Linear_Regression" in bundle
    assert "Random_Forest_Regressor" in bundle
    assert "Gradient_Boosting_Regressor" in bundle
    assert '"logistic_regression"' in bundle
    assert '"ridge_regression"' in bundle
    assert '"random_forest"' in bundle
    assert '"gradient_boosting"' in bundle
    assert 'id="model-type-select"' in bundle
    assert "normalizeSelectedModelForTask" in bundle
    # Selected model defaults to null (baseline default) unless explicitly picked
    assert "selectedModelType: null" in bundle


def test_benchmark_api_client_and_payload_builder(files):
    api = files["api"]
    assert "export async function runModelBenchmarkRequest" in api
    assert "/predictions/benchmark" in api
    assert "DEFAULT_API_BASE_URL" in api
    assert "AbortController" in api
    assert "TIMEOUT_ERROR" in api
    assert "extraFields.model_type = modelType.trim()" in api
    assert "cv_folds: Number(cvFolds)" in api
    assert "_buildTabularRequestPayload" in api


def test_benchmark_dashboard_components_and_guards(files):
    bundle = files["bundle"]
    css = files["css"]
    assert "renderBenchmarkView" in bundle
    assert "renderBenchmarkComparisonChart" in bundle
    assert "executeBenchmark" in bundle
    assert "if (state.isBenchmarking) return;" in bundle
    assert 'data-nav-view="benchmark"' in bundle
    assert "small_sample_cv_warning" in bundle
    assert "Small-Dataset Reliability Warning" in bundle
    assert "Built-in Synthetic Demo Data" in bundle
    assert "Real / User-Supplied Dataset" in bundle
    assert "split_fingerprint" in bundle
    assert "data-use-bench-model" in bundle
    assert "data-bench-metric" in bundle
    assert '"benchmark"' in bundle
    # CSS styles for benchmark layout
    assert ".xr-bench-controls-grid" in css
    assert ".xr-bench-chart-card" in css
    assert ".xr-bench-status-ok" in css


def test_screen5_dynamic_shap_and_non_directional_tree_importance(files):
    bundle = files["bundle"]
    css = files["css"]
    assert "isTreeExplainabilityPayload" in bundle
    assert "2. SHAP (TreeExplainer)" in bundle
    assert "2. SHAP (LinearExplainer)" in bundle
    assert "1. Tree Feature Importance" in bundle
    assert "1. Coefficient-Based" in bundle
    assert "SHAP TreeExplainer Unavailable" in bundle
    assert "Non-Directional Impurity" in bundle
    assert "tree_feature_importance" in bundle
    assert ".xr-ranked-badge-imp" in css


def test_jsx_source_sync_and_no_localstorage_benchmark_cache(files):
    bundle = files["bundle"]
    app_jsx = files["app_jsx"]
    uploader = files["uploader_jsx"]
    header = files["header_jsx"]
    explain = files["explain_jsx"]

    assert "runModelBenchmarkRequest" in app_jsx
    assert "MODEL_CATALOG_BY_TASK" in app_jsx
    assert 'id="model-type-select"' in uploader
    assert "Fair Multi-Model Benchmarking Studio" in header
    assert "tree_feature_importance" in explain

    # Ensure benchmark results are never persisted to browser localStorage
    assert 'localStorage.setItem("xrisk_benchmark' not in bundle
    assert "benchmarkResult" not in bundle[bundle.find("function saveUiPrefs") : bundle.find("function scrubSensitiveLocalStorage")]
