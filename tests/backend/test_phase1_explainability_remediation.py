"""
Tests for Phase 1 Explainability & Data Mapping Remediation:
- Risk distribution dictionary keys ("LOW RISK" and "LOW_RISK" support)
- Calibration bins observed_positive_rate verification
- Residual histogram range, bin_start, and bin_end verification
- Metric separation between classification and regression
"""
import io
import pytest


def _build_classification_csv(rows: int = 30) -> bytes:
    lines = ["age,income,sector,smoker,high_risk"]
    for i in range(rows):
        if i % 2 == 0:
            age = 55 + (i % 15)
            income = 28000 + (i * 200)
            sector = "healthcare" if i % 4 == 0 else "finance"
            smoker = "yes"
            risk = "1"
        else:
            age = 24 + (i % 12)
            income = 75000 + (i * 300)
            sector = "retail" if i % 3 == 0 else "tech"
            smoker = "no"
            risk = "0"
        lines.append(f"{age},{income},{sector},{smoker},{risk}")
    return "\n".join(lines).encode("utf-8")


def _build_regression_csv(rows: int = 30) -> bytes:
    lines = ["exposure_amount,debt_ratio,region,expected_loss"]
    for i in range(rows):
        exposure = 1000.0 + (i * 150.0)
        debt_ratio = round(0.15 + (i % 10) * 0.06, 3)
        region = "north" if i % 2 == 0 else "south"
        loss = round(0.08 * exposure + 500.0 * debt_ratio + (25.0 if region == "north" else -10.0), 2)
        lines.append(f"{exposure},{debt_ratio},{region},{loss}")
    return "\n".join(lines).encode("utf-8")


def test_classification_risk_distribution_and_calibration_mapping(auth_client):
    csv_bytes = _build_classification_csv(40)
    data = {
        "file": (io.BytesIO(csv_bytes), "clinical_risk.csv"),
        "target_column": "high_risk",
    }
    response = auth_client.post(
        "/api/v1/predictions/run",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True

    result = body["data"]
    eval_details = result["evaluation_details"]

    # Verify risk_distribution exists and supports both formatted and slug keys
    assert "risk_distribution" in eval_details
    risk_dist = eval_details["risk_distribution"]
    assert "NO RISK" in risk_dist and "NO_RISK" in risk_dist
    assert "LOW RISK" in risk_dist and "LOW_RISK" in risk_dist
    assert "MODERATE RISK" in risk_dist and "MODERATE_RISK" in risk_dist
    assert "HIGH RISK" in risk_dist and "HIGH_RISK" in risk_dist
    assert risk_dist["LOW RISK"] == risk_dist["LOW_RISK"]

    # Verify calibration_bins contains observed_positive_rate
    assert "calibration_bins" in eval_details
    for b in eval_details["calibration_bins"]:
        assert "observed_positive_rate" in b
        assert "mean_predicted_prob" in b
        assert 0.0 <= b["observed_positive_rate"] <= 1.0

    # Ensure no regression metrics exist on classification result
    metrics = result["metrics"]
    for reg_key in ("r2", "mae", "mse", "rmse"):
        assert reg_key not in metrics


def test_regression_residual_histogram_and_r2_metric(auth_client):
    csv_bytes = _build_regression_csv(40)
    data = {
        "file": (io.BytesIO(csv_bytes), "financial_loss.csv"),
        "target_column": "expected_loss",
    }
    response = auth_client.post(
        "/api/v1/predictions/run",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True

    result = body["data"]
    eval_details = result["evaluation_details"]

    # Verify residual histogram contains range, bin_start, and bin_end
    assert "residual_histogram" in eval_details
    res_hist = eval_details["residual_histogram"]
    assert len(res_hist) > 0
    for b in res_hist:
        assert "range" in b
        assert "bin_start" in b
        assert "bin_end" in b
        assert "count" in b
        assert b["bin_start"] <= b["bin_end"]

    # Verify R2 is present strictly under metrics (Model Evaluation)
    metrics = result["metrics"]
    assert "r2" in metrics
    assert "mae" in metrics
    assert "rmse" in metrics
    # Classification metrics must NOT exist
    for cls_key in ("accuracy", "brier_score", "roc_auc"):
        assert cls_key not in metrics
