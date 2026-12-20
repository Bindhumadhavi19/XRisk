import io

import pytest

from app.ml.preprocessing import TabularPreprocessor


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
        # Inject an occasional missing value to test train-only imputation
        age_str = "" if i == 4 else str(age)
        lines.append(f"{age_str},{income},{sector},{smoker},{risk}")
    return "\n".join(lines).encode("utf-8")


def _build_regression_csv(rows: int = 30) -> str:
    lines = ["exposure_amount,debt_ratio,region,expected_loss"]
    for i in range(rows):
        exposure = 1000.0 + (i * 150.0)
        debt_ratio = round(0.15 + (i % 10) * 0.06, 3)
        region = "north" if i % 2 == 0 else "south"
        loss = round(0.08 * exposure + 500.0 * debt_ratio + (25.0 if region == "north" else -10.0), 2)
        lines.append(f"{exposure},{debt_ratio},{region},{loss}")
    return "\n".join(lines)


def test_classification_csv_upload_pipeline_and_explainability(auth_client):
    csv_bytes = _build_classification_csv(30)
    data = {
        "file": (io.BytesIO(csv_bytes), "clinical_risk.csv"),
        "target_column": "high_risk",
    }
    response = auth_client.post(
        "/api/v1/predictions/run",
        data=data,
        content_type="multipart/form-data",
    )
    body = response.get_json()

    assert response.status_code == 200
    assert body["success"] is True

    result = body["data"]
    assert result["task_type"] == "classification"
    assert result["target_column"] == "high_risk"
    assert result["model"]["name"] == "L2_Logistic_Regression"
    assert set(result["model"]["classes"]) == {"0", "1"}

    # Classification metrics must be present; regression metrics must NOT be present
    metrics = result["metrics"]
    for cls_key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "brier_score"):
        assert cls_key in metrics
    for reg_key in ("mae", "mse", "rmse", "r2"):
        assert reg_key not in metrics
    assert metrics["accuracy"] >= 0.8

    # Leakage-free preprocessing metadata
    prep = result["preprocessing"]
    assert prep["fitted_on"] == "train_split_only"
    assert prep["fitted_train_rows"] == result["dataset_summary"]["train_rows"]
    assert "age" in prep["numerical_features"]
    assert "sector" in prep["categorical_features"]

    # Honest explainability & non-causality disclaimer
    explanation = result["explanation"]
    assert "does not" in explanation["causal_disclaimer"].lower() or "not be interpreted as causal" in explanation["causal_disclaimer"].lower()
    assert any("causation" in lim.lower() for lim in explanation["limitations"])
    assert len(explanation["feature_importances"]) > 0
    total_imp = sum(item["importance"] for item in explanation["feature_importances"])
    assert pytest.approx(total_imp, abs=1e-2) == 1.0

    # Predictions include class probabilities and local top factors
    assert len(result["predictions"]) == result["dataset_summary"]["test_rows"]
    first_pred = result["predictions"][0]
    assert "predicted_class" in first_pred
    assert "probabilities" in first_pred
    assert len(first_pred["top_factors"]) > 0


def test_regression_workflow_reports_only_regression_metrics(auth_client):
    csv_text = _build_regression_csv(30)
    response = auth_client.post(
        "/api/v1/predict",
        json={
            "csv_text": csv_text,
            "target_column": "expected_loss",
        },
    )
    body = response.get_json()

    assert response.status_code == 200
    result = body["data"]
    assert result["task_type"] == "regression"
    assert result["model"]["name"] == "Ridge_Linear_Regression"

    metrics = result["metrics"]
    for reg_key in ("mae", "mse", "rmse", "r2"):
        assert reg_key in metrics
    for cls_key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "brier_score"):
        assert cls_key not in metrics
    assert metrics["r2"] > 0.9

    first_pred = result["predictions"][0]
    assert "predicted_value" in first_pred
    assert "actual_value" in first_pred
    assert "residual" in first_pred
    assert len(first_pred["top_factors"]) > 0


def test_preprocessor_prevents_test_set_leakage():
    x_train = [
        {"amount": "10", "category": "A"},
        {"amount": "20", "category": "A"},
        {"amount": "30", "category": "B"},
        {"amount": "40", "category": "B"},
    ]
    # Test set has an extreme numerical outlier and an unseen category "UNSEEN_TEST_CAT"
    x_test = [
        {"amount": "9999999", "category": "UNSEEN_TEST_CAT"},
        {"amount": "", "category": ""},
    ]

    preprocessor = TabularPreprocessor()
    preprocessor.fit(x_train, ["amount", "category"])

    # Training mean of [10, 20, 30, 40] is 25.0, unaffected by 9999999 in x_test
    assert preprocessor._num_stats["amount"]["mean"] == 25.0
    assert preprocessor._num_stats["amount"]["median"] == 25.0
    assert "category=UNSEEN_TEST_CAT" not in preprocessor.encoded_feature_names

    transformed_test = preprocessor.transform(x_test)
    assert len(transformed_test) == 2
    # Missing amount in x_test[1] is imputed with training median (25.0) -> standardized to 0.0
    assert transformed_test[1][0] == pytest.approx(0.0, abs=1e-9)


def test_validation_errors_for_invalid_files_and_targets(auth_client, app):
    # 1. Invalid file extension
    res_ext = auth_client.post(
        "/api/v1/predictions/run",
        data={
            "file": (io.BytesIO(b"a,b\n1,2"), "notes.txt"),
            "target_column": "b",
        },
        content_type="multipart/form-data",
    )
    assert res_ext.status_code == 422
    assert res_ext.get_json()["error"]["code"] == "VALIDATION_ERROR"

    # 2. Missing target column in dataset
    csv_bytes = _build_classification_csv(15)
    res_missing_col = auth_client.post(
        "/api/v1/predictions/run",
        data={
            "file": (io.BytesIO(csv_bytes), "data.csv"),
            "target_column": "non_existent_target",
        },
        content_type="multipart/form-data",
    )
    assert res_missing_col.status_code == 422
    assert "available_columns" in res_missing_col.get_json()["error"]["details"]

    # 3. Insufficient rows (< 10)
    tiny_csv = "x,y\n1,0\n2,1\n3,0\n4,1\n"
    res_small = auth_client.post(
        "/api/v1/predictions/run",
        json={"csv_text": tiny_csv, "target_column": "y"},
    )
    assert res_small.status_code == 422
    assert res_small.get_json()["error"]["details"]["min_required_rows"] == 10

    # 4. Unsupported target type: non-numeric target with task_type="regression"
    text_target_csv = "\n".join(
        ["age,outcome"] + [f"{20 + i},{'high' if i % 2 == 0 else 'low'}" for i in range(16)]
    )
    res_bad_reg = auth_client.post(
        "/api/v1/predictions/run",
        json={
            "csv_text": text_target_csv,
            "target_column": "outcome",
            "task_type": "regression",
        },
    )
    assert res_bad_reg.status_code == 422

    # 5. Constant target column (only 1 unique value)
    constant_target_csv = "\n".join(
        ["age,outcome"] + [f"{20 + i},same_class" for i in range(16)]
    )
    res_const = auth_client.post(
        "/api/v1/predictions/run",
        json={"csv_text": constant_target_csv, "target_column": "outcome"},
    )
    assert res_const.status_code == 422

    # 6. File size limit enforcement
    app.config["MAX_CONTENT_LENGTH"] = 64
    res_oversize = auth_client.post(
        "/api/v1/predictions/run",
        data={
            "file": (io.BytesIO(csv_bytes), "large.csv"),
            "target_column": "high_risk",
        },
        content_type="multipart/form-data",
    )
    assert res_oversize.status_code in (413, 422)
