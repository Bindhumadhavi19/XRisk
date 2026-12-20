"""
Final Upgrade 2 — Professional Graphical Risk Visualization Verification Suite.

Covers:
1. 4-level semantic risk colors (green, yellow, orange, red) with accessible icons/legends and
   strict exclusion of any invented "Critical Risk" tier.
2. Risk gauge, stacked distribution bar, global importance, local SHAP, LIME, ROC/PR/Calibration,
   confusion heatmap, regression parity/residual scatter + histogram, and benchmark SVG charts.
3. Unavailable/empty states for missing explanations and curve payloads.
4. Integration check across all six ML estimators (linear + trees) and 12 built-in sector datasets.
5. Source/bundle synchronization and responsive Charcoal x Crimson CSS rules.
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.library import get_library_dataset, list_library_datasets, load_library_dataset_csv  # noqa: E402
from app.ml.pipeline import run_tabular_risk_pipeline  # noqa: E402
from app.ml.risk_mapping import RISK_LEVEL_SPECS  # noqa: E402

FRONTEND_DIR = REPO_ROOT / "frontend"
DIST_BUNDLE = FRONTEND_DIR / "dist" / "app.bundle.js"
RISK_CHARTS_JS = FRONTEND_DIR / "src" / "utils" / "riskCharts.js"
EXPLAIN_JSX = FRONTEND_DIR / "src" / "components" / "ExplainabilityPanel.jsx"
RESULTS_JSX = FRONTEND_DIR / "src" / "components" / "ResultsSummary.jsx"
STYLES_CSS = FRONTEND_DIR / "src" / "styles" / "index.css"
BUILD_DIST = FRONTEND_DIR / "build_dist.py"


def test_four_tier_risk_palette_accessible_and_no_critical_tier():
    """Verify strictly 4 semantic risk levels (green, yellow, orange, red) with accessible icons."""
    assert set(RISK_LEVEL_SPECS.keys()) == {"NO_RISK", "LOW_RISK", "MODERATE_RISK", "HIGH_RISK"}
    assert [RISK_LEVEL_SPECS[k]["color"] for k in ("NO_RISK", "LOW_RISK", "MODERATE_RISK", "HIGH_RISK")] == [
        "green",
        "yellow",
        "orange",
        "red",
    ]

    charts_text = RISK_CHARTS_JS.read_text(encoding="utf-8")
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    css_text = STYLES_CSS.read_text(encoding="utf-8")

    for tier in ("NO RISK", "LOW RISK", "MODERATE RISK", "HIGH RISK"):
        assert tier in charts_text
    assert "CRITICAL RISK" not in charts_text.upper()
    assert "CRITICAL RISK" not in bundle_text.upper()

    # Never rely on color alone: accessible symbols & ARIA roles/labels required
    for sym in ("✓", "◐", "▲", "◆"):
        assert sym in charts_text
    assert 'role="img"' in charts_text
    assert "aria-label=" in charts_text
    assert "--xr-risk-low: #EAB308" in css_text


def test_all_visualization_modules_and_unavailable_states_present():
    charts_text = RISK_CHARTS_JS.read_text(encoding="utf-8")
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    build_text = BUILD_DIST.read_text(encoding="utf-8")
    explain_jsx = EXPLAIN_JSX.read_text(encoding="utf-8")
    results_jsx = RESULTS_JSX.read_text(encoding="utf-8")

    # Shared module registered in build_dist and imported cleanly by bundle & JSX
    assert "riskCharts.js" in build_text
    assert "/src/utils/riskCharts.js" in bundle_text
    assert "riskCharts" in explain_jsx
    assert "riskCharts" in results_jsx

    # Core Upgrade 2 graphical builders present
    for fn_name in [
        "renderSemiCircularRiskGaugeHtml",
        "renderStackedRiskDistributionBarHtml",
        "renderHorizontalImportanceSvgHtml",
        "renderDivergingAttributionSvgHtml",
        "renderRegressionScatterPairHtml",
        "renderResidualHistogramSvgHtml",
        "renderBenchmarkComparisonSvgHtml",
        "buildClassificationCurveGeometry",
        "buildConfusionHeatmapData",
    ]:
        assert fn_name in charts_text
        assert fn_name in bundle_text

    # Honest unavailable / empty states without fabricated data
    assert "Explanation Unavailable" in bundle_text
    assert "SHAP TreeExplainer Unavailable" in bundle_text
    assert "SHAP LinearExplainer Unavailable" in bundle_text
    assert "Classification Curves Unavailable" in bundle_text
    assert "Holdout Scatter Plots Unavailable" in charts_text
    assert "Unavailable (" in charts_text


def test_responsive_chart_css_and_charcoal_crimson_theme():
    css_text = STYLES_CSS.read_text(encoding="utf-8")
    assert "#100A0D" in css_text
    assert "#E11D48" in css_text
    for cls in [
        ".xr-semi-gauge-card",
        ".xr-semi-gauge-legend",
        ".xr-dist-stacked-track",
        ".xr-svg-chart-shell",
        ".xr-svg-chart",
        ".xr-cm-cell-pct",
    ]:
        assert cls in css_text
    assert re.search(r"@media\s*\(max-width:\s*768px\)", css_text)
    assert re.search(r"@media\s*\(max-width:\s*640px\)", css_text)


def test_all_six_estimators_produce_real_visualization_payloads():
    """Verify all 6 ML models output complete, valid chart payloads without error."""
    _, cls_csv = load_library_dataset_csv("healthcare_clinical_risk")
    cls_meta = get_library_dataset("healthcare_clinical_risk")
    cls_sample = {k: v for k, v in cls_meta["preview_rows"][0].items() if k != "readmission_risk"}
    for model_type in ("logistic_regression", "random_forest_classifier", "gradient_boosting_classifier"):
        out = run_tabular_risk_pipeline(
            target_column="readmission_risk",
            csv_text=cls_csv,
            dataset_id="healthcare_clinical_risk",
            task_type="classification",
            model_type=model_type,
            input_record=cls_sample,
        )
        assert out["task_type"] == "classification"
        assert out["primary_prediction"]["risk_assessment"]["code"] in RISK_LEVEL_SPECS
        ed = out["evaluation_details"]
        assert len(ed["roc_curve"]) >= 2
        assert len(ed["pr_curve"]) >= 2
        assert len(ed["calibration_bins"]) >= 1
        assert len(ed["confusion_matrix"]["matrix"]) >= 2
        assert sum(ed["risk_distribution"].values()) > 0
        assert len(out["explanation"]["feature_importances"]) >= 3
        assert out["explanation"]["shap"]["status"] == "ok"
        assert out["primary_prediction"]["lime_explanation"]["status"] == "ok"

    _, reg_csv = load_library_dataset_csv("agriculture_crop_yield")
    reg_meta = get_library_dataset("agriculture_crop_yield")
    reg_sample = {k: v for k, v in reg_meta["preview_rows"][0].items() if k != "yield_tons_per_hectare"}
    for model_type in ("ridge_regression", "random_forest_regressor", "gradient_boosting_regressor"):
        out = run_tabular_risk_pipeline(
            target_column="yield_tons_per_hectare",
            csv_text=reg_csv,
            dataset_id="agriculture_crop_yield",
            task_type="regression",
            model_type=model_type,
            input_record=reg_sample,
        )
        assert out["task_type"] == "regression"
        ed = out["evaluation_details"]
        assert len(ed["scatter_points"]) >= 5
        assert len(ed["residual_histogram"]) >= 3
        assert "mean_residual" in ed["residual_summary"]
        assert len(out["explanation"]["feature_importances"]) >= 3
        assert out["explanation"]["shap"]["status"] == "ok"
        assert out["primary_prediction"]["lime_explanation"]["status"] == "ok"


def test_all_12_sector_datasets_and_indian_names_preserved():
    datasets = [d for d in list_library_datasets() if d.get("origin") == "built_in"]
    assert len(datasets) == 12
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    for ds in datasets:
        assert ds["sector"] in bundle_text
    for companion in (
        "Dr. Ananya", "Arjun", "Kavya", "Veer", "Dhara", "Vikram",
        "Meera", "Aditya", "Ishani", "Diya", "Rohan", "Aadhya",
    ):
        assert f'name: "{companion}"' in bundle_text
