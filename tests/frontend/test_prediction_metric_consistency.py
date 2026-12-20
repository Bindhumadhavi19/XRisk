"""
Regression tests for XRisk Prediction Result Metric Consistency.

Verifies:
1. Backend classification predictions expose independent adverse-class risk metadata
   (`positive_risk_class`, `risk_score`, `probabilities`, `metrics.positive_class`).
2. Backend regression predictions expose exact continuous `predicted_value` and
   evaluation metrics (`mae`, `r2`) without fabricating probabilities or percentages.
3. Frontend bundle (`app.bundle.js`) and React source (`ExplainabilityPanel.jsx`)
   independently resolve Risk Probability (adverse-class posterior) and Prediction
   Certainty (maximum class posterior), never interchanging them.
4. Classification labels containing `"low_risk"` / `"no_risk"` are excluded from adverse-risk
   matching (regression test for `"low_risk".includes("risk")` bug).
5. Regression prediction cards display exact numerical predictions and holdout evaluation
   metrics, never probability or confidence percentages.
"""

from pathlib import Path
import re
import pytest

from app import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = REPO_ROOT / "frontend" / "dist" / "app.bundle.js"
EXPLAIN_JSX_PATH = REPO_ROOT / "frontend" / "src" / "components" / "ExplainabilityPanel.jsx"


@pytest.fixture(scope="module")
def bundle_text():
    assert BUNDLE_PATH.exists(), f"app.bundle.js not found at {BUNDLE_PATH}"
    return BUNDLE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def explain_jsx_text():
    assert EXPLAIN_JSX_PATH.exists(), f"ExplainabilityPanel.jsx not found at {EXPLAIN_JSX_PATH}"
    return EXPLAIN_JSX_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def client():
    import sys
    from app.database import mongo

    backend_tests_dir = str(REPO_ROOT / "tests" / "backend")
    if backend_tests_dir not in sys.path:
        sys.path.insert(0, backend_tests_dir)
    from conftest import InMemoryMongoClient, create_authenticated_client

    app = create_app("testing")
    app.config["TESTING"] = True
    mongo.init_app(app, client=InMemoryMongoClient())
    yield create_authenticated_client(app)


def test_backend_healthcare_classification_separates_adverse_and_max_probabilities(client):
    """Verify Healthcare backend prediction clearly identifies high_risk as positive_risk_class."""
    payload = {
        "dataset_id": "healthcare_clinical_risk",
        "target_column": "readmission_risk",
        "task_type": "classification",
        "input_record": {
            "patient_age": 30,
            "systolic_bp": 112,
            "bmi": 22.5,
            "cholesterol_mg_dl": 165,
            "smoker": "no",
            "diabetes_history": "no",
        },
    }
    resp = client.post("/api/v1/predictions/run", json=payload)
    assert resp.status_code == 200
    body = resp.get_json()
    data = body.get("data", body)

    assert data["task_type"] == "classification"
    primary = data["primary_prediction"]
    probs = primary["probabilities"]
    risk = primary["risk_assessment"]

    assert "high_risk" in probs and "low_risk" in probs
    assert risk["positive_risk_class"] == "high_risk"
    assert data["metrics"]["positive_class"] == "high_risk"
    assert abs(risk["risk_score"] - probs["high_risk"]) <= 1e-4

    # For a healthy baseline profile, low_risk probability exceeds high_risk probability
    assert probs["low_risk"] > probs["high_risk"]
    assert max(probs.values()) == probs["low_risk"]
    assert risk["risk_score"] < 0.20
    assert risk["category"] == "NO RISK"


def test_backend_regression_returns_exact_numerical_value_without_probabilities(client):
    """Verify Finance regression response provides exact scalar prediction and evaluation metrics without probabilities."""
    payload = {
        "dataset_id": "financial_credit_loss",
        "target_column": "expected_loss_usd",
        "task_type": "regression",
    }
    resp = client.post("/api/v1/predictions/run", json=payload)
    assert resp.status_code == 200
    body = resp.get_json()
    data = body.get("data", body)

    assert data["task_type"] == "regression"
    primary = data["primary_prediction"]
    assert isinstance(primary["predicted_value"], (int, float))
    assert "probabilities" not in primary
    assert "risk_score" not in primary["risk_assessment"]
    assert "risk_percentage" not in primary["risk_assessment"]
    assert "mae" in data["metrics"]
    assert "r2" in data["metrics"]


def test_bundle_resolves_risk_probability_and_certainty_independently(bundle_text):
    """Verify bundle defines independent resolver and never interchanges Risk Probability with Certainty."""
    assert "export function resolveClassificationRiskAndCertainty" in bundle_text
    assert "isBenignClassLabel" in bundle_text
    assert "isAdverseClassLabel" in bundle_text

    # Guard against regression: low_risk must never be matched as adverse by substring '.includes("risk")'
    assert 'toLowerCase().includes("risk")' not in bundle_text

    # Step 3 must not fall back from riskProbPct to confidencePct under the Risk Probability label
    assert (
        'const displayRisk = riskProbPct !== null ? `${riskProbPct}%` : (confidencePct !== null ? `${confidencePct}%` : "N/A")'
        not in bundle_text
    )

    # Check both labels exist cleanly in Step 3 hero card
    assert "Model-Estimated Risk Probability" in bundle_text
    assert "Prediction Certainty:" in bundle_text
    assert "Adverse risk class:" in bundle_text


def test_bundle_benign_labels_excluded_from_adverse_matching(bundle_text):
    """Verify benign labels (low_risk, no_risk, safe, benign) are excluded before checking adverse labels."""
    fn_match = re.search(
        r"function isAdverseClassLabel\(label\)\s*\{(.*?)\}",
        bundle_text,
        re.DOTALL,
    )
    assert fn_match is not None
    fn_body = fn_match.group(1)
    assert "isBenignClassLabel(kl)" in fn_body


def test_bundle_regression_hero_uses_exact_numerical_prediction_never_percentage(bundle_text):
    """Verify regression result card uses formatExactNumericalPrediction and evaluation metrics without %."""
    assert "export function formatExactNumericalPrediction" in bundle_text
    assert "Predicted Numerical Output" in bundle_text

    # Extract regression else branch in Step 3 hero card
    reg_match = re.search(
        r"// Regression: NEVER use percentage or confidence\.(.*?)heroMetricBoxHtml = `(.*?)`;\s*\}",
        bundle_text,
        re.DOTALL,
    )
    assert reg_match is not None
    reg_block = reg_match.group(1)
    reg_template = reg_match.group(2)
    assert "formatExactNumericalPrediction" in reg_block
    assert "Holdout MAE:" in reg_block
    assert "Holdout R²:" in reg_block
    assert "xr-confidence-bar-track" not in reg_template
    assert "Prediction Certainty" not in reg_template
    assert "Risk Probability" not in reg_template


def test_explainability_panel_jsx_parity(explain_jsx_text):
    """Verify React ExplainabilityPanel.jsx excludes low_risk/no_risk from adverse matching and preserves exact regression precision."""
    assert "explicitBenign" in explain_jsx_text
    assert "low_risk" in explain_jsx_text
    assert "!explicitBenign.has(kl) && explicitAdverse.has(kl)" in explain_jsx_text
    assert "Prediction Certainty" in explain_jsx_text
    assert "Model Risk Probability" in explain_jsx_text
    assert "Number(predVal.toFixed(4))" in explain_jsx_text
