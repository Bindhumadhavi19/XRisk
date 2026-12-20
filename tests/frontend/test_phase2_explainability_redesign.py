"""
Automated verification of frontend/dist/app.bundle.js for Phase 2:
Redesign XRisk Screen 5 – Prediction Explanation & Feature Attribution.
"""
from pathlib import Path
import re
import pytest

BUNDLE_PATH = Path(__file__).resolve().parents[2] / "frontend" / "dist" / "app.bundle.js"


@pytest.fixture(scope="module")
def bundle_text():
    assert BUNDLE_PATH.exists(), f"app.bundle.js not found at {BUNDLE_PATH}"
    return BUNDLE_PATH.read_text(encoding="utf-8")


def test_screen_5_overview_card_and_gauge(bundle_text):
    assert "renderPredictionOverviewCard" in bundle_text
    assert "xr-overview-hero-card" in bundle_text
    assert "xr-gauge-svg" in bundle_text
    assert "Risk Probability" in bundle_text


def test_screen_5_global_feature_importance(bundle_text):
    assert "renderGlobalFeatureImportanceCard" in bundle_text
    assert "xr-ranked-feature-row" in bundle_text
    assert "Increases Risk" in bundle_text
    assert "Mitigates Risk" in bundle_text
    assert "Standardized weight:" in bundle_text


def test_screen_5_local_diverging_attribution(bundle_text):
    assert "renderLocalAttributionCard" in bundle_text
    assert "Instance-Level Diverging Feature Attribution" in bundle_text
    assert "xr-diverging-center-line" in bundle_text
    assert "xr-diverging-bar-neg" in bundle_text
    assert "xr-diverging-bar-pos" in bundle_text
    assert "xr-diverging-zero-marker" in bundle_text
    assert "xr-diverging-legend-zero" in bundle_text
    assert "xr-baseline-note-box" in bundle_text


def test_screen_5_explanation_summary_and_governance(bundle_text):
    assert "renderExplanationSummaryCard" in bundle_text
    assert "Executive Explanation Summary" in bundle_text
    assert "Primary Risk Drivers" in bundle_text
    assert "Primary Mitigating Factors" in bundle_text
    assert "Important Methodological Disclaimer" in bundle_text


def test_strict_rules_no_shap_or_lime_claims(bundle_text):
    # Ensure neither SHAP nor LIME is claimed in the explainability module text
    assert "SHAP-style" not in bundle_text
    assert "LIME explanations" not in bundle_text


def test_regression_displays_predicted_value_no_pseudo_confidence(bundle_text):
    assert "Predicted Numerical Value" in bundle_text
    assert "Holdout Test MAE" in bundle_text
    assert "Holdout R² Variance" in bundle_text
