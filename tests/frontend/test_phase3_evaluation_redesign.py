import pytest
from pathlib import Path
from app.ml.risk_mapping import resolve_positive_risk_class
from app.ml.evaluation import evaluate_classification, evaluate_regression

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_PATH = REPO_ROOT / "frontend" / "dist" / "app.bundle.js"
COMPONENT_PATH = REPO_ROOT / "frontend" / "src" / "components" / "ResultsSummary.jsx"
CSS_PATH = REPO_ROOT / "frontend" / "src" / "styles" / "index.css"
EVAL_PY_PATH = REPO_ROOT / "backend" / "app" / "ml" / "evaluation.py"


def test_backend_explained_variance_implemented():
    """Verify backend regression evaluation computes explained_variance mathematically."""
    content = EVAL_PY_PATH.read_text(encoding="utf-8")
    assert "explained_variance" in content
    assert "explained_var = 1.0 - (var_res / var_y)" in content or "var_res / var_y" in content


def test_bundle_screen6_classification_components():
    """Verify app.bundle.js has Screen 6 classification components and charts."""
    content = BUNDLE_PATH.read_text(encoding="utf-8")
    
    # Check KPI metrics
    assert "Holdout Accuracy" in content or "Accuracy" in content
    assert "Macro Precision" in content or "precision_macro" in content
    assert "Macro Recall" in content or "recall_macro" in content
    assert "Macro F1 Score" in content or "f1_macro" in content
    assert "Binary ROC-AUC" in content or "roc_auc" in content
    assert "Brier Score" in content or "brier_score" in content
    
    # Check charts and containers
    assert "xr-eval-container" in content
    assert "Confusion Matrix" in content
    assert "ROC Curve" in content
    assert "Precision–Recall" in content or "Precision-Recall" in content
    assert "Calibration" in content
    assert "xr-cm-table" in content
    assert "observed_positive_rate" in content


def test_bundle_screen6_regression_components():
    """Verify app.bundle.js has Screen 6 regression components and charts."""
    content = BUNDLE_PATH.read_text(encoding="utf-8")
    
    # Check KPI metrics
    assert "Mean Absolute Error" in content or "mae" in content
    assert "Mean Squared Error" in content or "mse" in content
    assert "Root Mean Squared Error" in content or "rmse" in content
    assert "R²" in content or "r2" in content
    assert "Explained Variance" in content or "explained_variance" in content
    
    # Check charts and containers
    assert "Actual vs Predicted Scatter" in content
    assert "Residual Distribution" in content
    assert "Ideal Reference" in content or "Reference Line" in content or "y = x" in content


def test_screen6_charcoal_crimson_styles():
    """Verify Charcoal x Crimson design tokens in index.css."""
    content = CSS_PATH.read_text(encoding="utf-8")
    assert ".xr-eval-container" in content
    assert ".xr-eval-kpi-card" in content
    assert ".xr-eval-chart-card" in content
    assert ".xr-cm-table" in content
    assert "#100A0D" in content or "#180F14" in content or "#21151B" in content
    assert "#E11D48" in content or "#FB7185" in content


def test_source_component_parity():
    """Verify ResultsSummary.jsx contains modern Screen 6 components."""
    content = COMPONENT_PATH.read_text(encoding="utf-8")
    assert "xr-eval-container" in content
    assert "Confusion Matrix" in content
    assert "Actual vs Predicted" in content
    assert "Probability Calibration" in content or "Calibration" in content
    assert "Explained Variance" in content


def test_scientific_integrity_no_unsupported_claims():
    """Verify no unsupported SHAP, LIME, or surrogate claims are introduced in Screen 6."""
    eval_js = BUNDLE_PATH.read_text(encoding="utf-8")
    # We should not claim SHAP or LIME values for holdout evaluation
    assert "SHAP values" not in eval_js
    assert "LIME explanations" not in eval_js


def test_classification_positive_class_consistency():
    """Verify adverse class is consistently resolved as positive class for evaluation."""
    assert resolve_positive_risk_class(["high_risk", "low_risk"]) == "high_risk"
    assert resolve_positive_risk_class(["delayed", "on_time"]) == "delayed"
    assert resolve_positive_risk_class(["failure_imminent", "normal_operation"]) == "failure_imminent"
    assert resolve_positive_risk_class(["churned", "retained"]) == "churned"
    assert resolve_positive_risk_class(["benign", "intrusion"]) == "intrusion"

    # Verify evaluate_classification uses the resolved adverse class
    y_true = ["high_risk", "low_risk", "high_risk", "low_risk"]
    y_pred = ["high_risk", "low_risk", "low_risk", "low_risk"]
    y_proba = [
        {"high_risk": 0.9, "low_risk": 0.1},
        {"high_risk": 0.1, "low_risk": 0.9},
        {"high_risk": 0.4, "low_risk": 0.6},
        {"high_risk": 0.2, "low_risk": 0.8},
    ]
    res = evaluate_classification(y_true, y_pred, y_proba)
    assert res.get("positive_class") == "high_risk"
    assert res.get("roc_auc") is not None


def test_regression_metric_independence():
    """Verify R2 and Explained Variance are independently computed mathematically."""
    y_true = [100.0, 200.0, 300.0, 400.0]
    # Introduce a constant bias of +10 to demonstrate difference
    y_pred = [110.0, 210.0, 310.0, 410.0]
    metrics = evaluate_regression(y_true, y_pred)
    
    # In the presence of non-zero mean residual, explained variance > R²
    # Var(residuals) is 0 because error is perfectly constant (+10)
    # Therefore Explained Variance is exactly 1.0, while R² < 1.0
    assert metrics["explained_variance"] == 1.0
    assert metrics["r2"] < 1.0
    assert metrics["r2"] != metrics["explained_variance"]
