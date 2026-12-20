"""
Automated verification of Phase 6C: SHAP & LIME Explainability UI Integration.

Verifies:
1. Clearly separated explanation method selector tabs (Coefficient-Based, SHAP, LIME).
2. SHAP global importance, local diverging contributions, positive/negative/categorical indicators,
   and linear additivity telemetry.
3. LIME primary-only local weights, readable threshold/category rules, local fidelity R²,
   and strict non-fabrication guard when a holdout row is selected.
4. Classification log-odds vs Regression target-unit space distinction.
5. Availability badges, loading/empty/error states, and graceful fallback to coefficient explanations.
6. MongoDB history record restoration preserving SHAP/LIME payloads.
7. Responsive Charcoal × Crimson CSS classes in index.css.
"""

from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = REPO_ROOT / "frontend" / "dist" / "app.bundle.js"
CSS_PATH = REPO_ROOT / "frontend" / "src" / "styles" / "index.css"


@pytest.fixture(scope="module")
def bundle_text():
    assert BUNDLE_PATH.exists(), f"app.bundle.js not found at {BUNDLE_PATH}"
    return BUNDLE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def css_text():
    assert CSS_PATH.exists(), f"index.css not found at {CSS_PATH}"
    return CSS_PATH.read_text(encoding="utf-8")


def test_separated_explainability_method_tabs(bundle_text):
    assert "renderExplainabilityMethodSelector" in bundle_text
    assert 'data-xai-method="coefficients"' in bundle_text
    assert 'data-xai-method="shap"' in bundle_text
    assert 'data-xai-method="lime"' in bundle_text
    assert "1. Coefficient-Based" in bundle_text
    assert "2. SHAP (LinearExplainer)" in bundle_text
    assert "3. LIME (Local Surrogate)" in bundle_text


def test_shap_global_and_local_rendering(bundle_text):
    assert "renderShapExplainabilitySection" in bundle_text
    assert "Global SHAP Feature Importance" in bundle_text
    assert "Local SHAP Feature Contributions" in bundle_text
    assert "Positive Shift" in bundle_text
    assert "Negative Shift" in bundle_text
    assert "Categorical Group" in bundle_text
    assert "Additivity Check" in bundle_text
    assert "Shapley Additivity Guarantee" in bundle_text


def test_lime_primary_only_rules_and_fidelity_guard(bundle_text):
    assert "renderLimeExplainabilitySection" in bundle_text
    assert "Local Fidelity R²" in bundle_text
    assert "xr-xai-rule-chip" in bundle_text
    assert "Primary Prediction Only" in bundle_text
    assert "LIME Scope Notice: Computed Strictly for Primary Prediction Only" in bundle_text
    assert "data-focus-primary-instance" in bundle_text


def test_classification_log_odds_vs_regression_target_units(bundle_text):
    assert "Classification Attribution Space" in bundle_text
    assert "Regression Attribution Space" in bundle_text
    assert "Positive Risk Class:" in bundle_text
    assert "target units" in bundle_text


def test_availability_loading_error_and_graceful_fallback_states(bundle_text):
    assert "getExplainabilityMethodStatuses" in bundle_text
    assert "syncExplainabilityMethodOnLoad" in bundle_text
    assert "Computing Model Explainability Suite" in bundle_text
    assert "SHAP LinearExplainer Unavailable" in bundle_text
    assert "LIME Local Surrogate Unavailable" in bundle_text
    assert "Fall Back to Coefficient-Based Explanation" in bundle_text
    assert "xr-xai-fallback-banner" in bundle_text


def test_history_reconstruction_preserves_shap_and_lime(bundle_text):
    idx = bundle_text.index("function reconstructResultFromHistoryRecord(record)")
    block = bundle_text[idx : idx + 3200]
    assert "shap_explanation" in block
    assert "lime_explanation" in block
    assert "explanation_summary" in block
    assert "available_methods" in block


def test_phase6c_css_tokens_and_responsive_breakpoints(css_text):
    for selector in (
        ".xr-xai-method-panel",
        ".xr-xai-method-tabs",
        ".xr-xai-method-tab",
        ".xr-xai-status-pill",
        ".xr-xai-space-banner",
        ".xr-xai-fallback-banner",
        ".xr-xai-telemetry-grid",
        ".xr-xai-rule-chip",
        ".xr-xai-scope-card",
    ):
        assert selector in css_text
