"""
Comprehensive test suite for Phase 6B: Advanced Explainability (SHAP + LIME).

Covers:
1. Classification SHAP LinearExplainer in log-odds space and regression in target units.
2. Explicit positive/adverse class alignment (e.g., 'high_risk' even when 'high_risk' < 'low_risk').
3. Original feature-domain LIME TabularExplainer restricted strictly to primary_prediction.
4. Handling of categorical (one-hot) and numerical (standardized) features.
5. Exact SHAP additivity validation and LIME local fidelity reporting.
6. Graceful fallback preserving standardized coefficient explanations when SHAP or LIME
   fails or dependencies are unavailable.
7. API & MongoDB history persistence consistency and unchanged prediction outputs.
"""

from unittest.mock import patch
import pytest

from app import create_app
from app.ml import advanced_explainability as adv_xai
from app.ml.pipeline import run_tabular_risk_pipeline


@pytest.fixture(scope="module")
def client():
    from pathlib import Path
    import sys
    from app.database import mongo

    backend_tests_dir = str(Path(__file__).resolve().parent)
    if backend_tests_dir not in sys.path:
        sys.path.insert(0, backend_tests_dir)
    from conftest import InMemoryMongoClient, create_authenticated_client

    app = create_app("testing")
    app.config["TESTING"] = True
    mongo.init_app(app, client=InMemoryMongoClient())
    yield create_authenticated_client(app)


def test_classification_shap_log_odds_positive_class_alignment(client):
    """
    Verify SHAP LinearExplainer explains binary classification in log-odds space aligned with
    positive_risk_class ('high_risk' at index 0 < 'low_risk'), NOT alphabetical class[1].
    """
    high_risk_profile = {
        "patient_age": 72,
        "systolic_bp": 172,
        "bmi": 34.5,
        "cholesterol_mg_dl": 278,
        "smoker": "yes",
        "diabetes_history": "yes",
    }
    resp = client.post(
        "/api/v1/predictions/run",
        json={
            "dataset_id": "healthcare_clinical_risk",
            "target_column": "readmission_risk",
            "task_type": "classification",
            "input_record": high_risk_profile,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]

    expl = data["explanation"]
    primary = data["primary_prediction"]

    # Existing coefficient-based explanation preserved intact
    assert expl["method"] == "standardized_model_coefficients"
    assert len(expl["feature_importances"]) > 0
    assert len(primary["top_factors"]) > 0
    assert set(expl["available_methods"]) == {
        "standardized_model_coefficients",
        "shap_linear_explainer",
        "lime_tabular",
    }

    # SHAP verification (genuine LinearExplainer, log-odds, high_risk positive class)
    shap_meta = expl["shap"]
    assert shap_meta["status"] == "ok"
    assert shap_meta["explainer"] == "LinearExplainer"
    assert shap_meta["target_space"] == "log_odds"
    assert shap_meta["positive_class"] == "high_risk"
    assert len(shap_meta["global_importances"]) == 6

    shap_primary = primary["shap_explanation"]
    assert shap_primary["status"] == "ok"
    assert shap_primary["positive_class"] == "high_risk"
    assert shap_primary["target_space"] == "log_odds"
    assert shap_primary["additivity_error"] < 1e-4

    # Since high_risk_profile yields high probability of 'high_risk', prediction log-odds > base_value
    assert primary["probabilities"]["high_risk"] > 0.5
    assert shap_primary["prediction_value"] > shap_primary["base_value"]

    # Dominant positive driver contributions must push log-odds upward (> 0) for high_risk profile
    by_feat = {f["feature"]: f["contribution"] for f in shap_primary["top_factors"]}
    assert any(val > 0 for val in by_feat.values())
    if "smoker" in by_feat:
        assert by_feat["smoker"] > 0
    if "diabetes_history" in by_feat:
        assert by_feat["diabetes_history"] > 0


def test_lime_runs_strictly_on_primary_prediction_with_domain_features(client):
    """
    Verify LIME runs ONLY on primary_prediction (not holdout rows), uses original domain features
    (categorical + numerical), and targets positive_class ('high_risk').
    """
    resp = client.post(
        "/api/v1/predictions/run",
        json={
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
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]

    lime_meta = data["explanation"]["lime"]
    assert lime_meta["status"] == "ok"
    assert lime_meta["scope"] == "primary_prediction_only"
    assert lime_meta["domain_space"] == "original_pre_encoded_features"
    assert lime_meta["positive_class"] == "high_risk"
    assert lime_meta["discretize_continuous"] is False

    lime_primary = data["primary_prediction"]["lime_explanation"]
    assert lime_primary["status"] == "ok"
    assert lime_primary["positive_class"] == "high_risk"
    assert lime_primary["local_fidelity_r2"] is not None
    assert len(lime_primary["top_factors"]) > 0

    # Original source feature names preserved cleanly (no raw one-hot '=' in 'feature' field)
    orig_features = {
        "patient_age",
        "systolic_bp",
        "bmi",
        "cholesterol_mg_dl",
        "smoker",
        "diabetes_history",
    }
    for factor in lime_primary["top_factors"]:
        assert factor["feature"] in orig_features
        assert "rule" in factor

    # Holdout rows must have SHAP but NEVER LIME (controlling request latency)
    assert len(data["predictions"]) > 0
    for row in data["predictions"]:
        assert row["shap_explanation"]["status"] == "ok"
        assert "lime_explanation" not in row


def test_regression_shap_and_lime_with_categorical_and_numerical_features(client):
    """
    Verify SHAP & LIME work accurately for Ridge regression with mixed numerical + categorical features
    (Agriculture crop yield with irrigation_type & seed_variety, Finance credit loss with sector).
    """
    resp = client.post(
        "/api/v1/predictions/run",
        json={
            "dataset_id": "agriculture_crop_yield",
            "target_column": "yield_tons_per_hectare",
            "task_type": "regression",
            "input_record": {
                "rainfall_mm": 660,
                "soil_nitrogen_ppm": 53,
                "avg_temp_c": 26.4,
                "irrigation_type": "drip",
                "seed_variety": "hybrid_a",
            },
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["task_type"] == "regression"

    shap_meta = data["explanation"]["shap"]
    assert shap_meta["status"] == "ok"
    assert shap_meta["target_space"] == "target_units"
    assert shap_meta["positive_class"] is None

    # One-hot categorical columns ('irrigation_type', 'seed_variety') aggregated to 5 source features
    shap_feats = {f["feature"] for f in shap_meta["global_importances"]}
    assert shap_feats == {
        "rainfall_mm",
        "soil_nitrogen_ppm",
        "avg_temp_c",
        "irrigation_type",
        "seed_variety",
    }

    shap_primary = data["primary_prediction"]["shap_explanation"]
    assert shap_primary["status"] == "ok"
    assert shap_primary["additivity_error"] < 1e-4

    # LIME regression checks
    lime_meta = data["explanation"]["lime"]
    assert lime_meta["status"] == "ok"
    assert lime_meta["mode"] == "regression"
    assert lime_meta["positive_class"] is None

    lime_primary = data["primary_prediction"]["lime_explanation"]
    assert lime_primary["status"] == "ok"
    assert lime_primary["local_fidelity_r2"] is not None
    assert lime_primary["local_fidelity_r2"] > 0.90  # Ridge is linear -> high local R²
    assert len(lime_primary["top_factors"]) == 5


def test_shap_failure_falls_back_gracefully_preserving_coefficients_and_lime():
    """Verify baseline explanations and LIME remain valid if SHAP import/execution fails."""
    csv_sample = (
        "age,bp,smoker,risk\n"
        "25,110,no,low_risk\n"
        "32,118,no,low_risk\n"
        "40,122,no,low_risk\n"
        "58,155,yes,high_risk\n"
        "65,168,yes,high_risk\n"
        "70,175,yes,high_risk\n"
        "29,115,no,low_risk\n"
        "62,162,yes,high_risk\n"
        "48,135,no,low_risk\n"
        "67,170,yes,high_risk\n"
        "35,120,no,low_risk\n"
        "60,160,yes,high_risk\n"
    )
    with patch.object(adv_xai, "_import_shap_stack", side_effect=ImportError("No module named 'shap'")):
        res = run_tabular_risk_pipeline(
            target_column="risk",
            csv_text=csv_sample,
            task_type="classification",
        )

    assert res["primary_prediction"]["predicted_class"] in {"high_risk", "low_risk"}
    assert res["explanation"]["method"] == "standardized_model_coefficients"
    assert len(res["explanation"]["feature_importances"]) > 0
    assert len(res["primary_prediction"]["top_factors"]) > 0

    assert res["explanation"]["shap"]["status"] == "unavailable"
    assert "ImportError" in res["explanation"]["shap"]["reason"]
    assert res["primary_prediction"]["shap_explanation"]["status"] == "unavailable"

    # LIME and baseline still active
    assert "standardized_model_coefficients" in res["explanation"]["available_methods"]
    assert "shap_linear_explainer" not in res["explanation"]["available_methods"]
    assert res["explanation"]["lime"]["status"] == "ok"


def test_lime_failure_falls_back_gracefully_preserving_coefficients_and_shap():
    """Verify baseline explanations and SHAP remain valid if LIME import/execution fails."""
    csv_sample = (
        "f1,f2,cat,target\n"
        "10,20,a,100\n"
        "15,25,b,130\n"
        "20,30,a,160\n"
        "25,35,b,190\n"
        "30,40,a,220\n"
        "35,45,b,250\n"
        "40,50,a,280\n"
        "45,55,b,310\n"
        "50,60,a,340\n"
        "55,65,b,370\n"
        "60,70,a,400\n"
        "65,75,b,430\n"
    )
    with patch.object(adv_xai, "_import_lime_stack", side_effect=RuntimeError("Simulated LIME failure")):
        res = run_tabular_risk_pipeline(
            target_column="target",
            csv_text=csv_sample,
            task_type="regression",
        )

    assert isinstance(res["primary_prediction"]["predicted_value"], float)
    assert res["explanation"]["method"] == "standardized_model_coefficients"
    assert len(res["explanation"]["feature_importances"]) == 3
    assert len(res["primary_prediction"]["top_factors"]) == 3

    assert res["explanation"]["lime"]["status"] == "unavailable"
    assert "RuntimeError" in res["explanation"]["lime"]["reason"]
    assert res["primary_prediction"]["lime_explanation"]["status"] == "unavailable"

    assert res["explanation"]["shap"]["status"] == "ok"
    assert "shap_linear_explainer" in res["explanation"]["available_methods"]
    assert "lime_tabular" not in res["explanation"]["available_methods"]


def test_predictions_unchanged_before_and_after_advanced_explainability():
    """Verify predictions and metrics are bit-for-bit identical even when SHAP and LIME fail."""
    csv_sample = (
        "x1,x2,cat,y\n"
        "1,5,yes,1\n"
        "2,6,no,0\n"
        "3,7,yes,1\n"
        "4,8,no,0\n"
        "5,9,yes,1\n"
        "6,10,no,0\n"
        "7,11,yes,1\n"
        "8,12,no,0\n"
        "9,13,yes,1\n"
        "10,14,no,0\n"
        "11,15,yes,1\n"
        "12,16,no,0\n"
    )
    res_xai = run_tabular_risk_pipeline(target_column="y", csv_text=csv_sample, task_type="classification")

    with (
        patch.object(adv_xai, "_import_shap_stack", side_effect=ImportError("no shap")),
        patch.object(adv_xai, "_import_lime_stack", side_effect=ImportError("no lime")),
    ):
        res_base = run_tabular_risk_pipeline(target_column="y", csv_text=csv_sample, task_type="classification")

    assert res_xai["metrics"] == res_base["metrics"]
    assert res_xai["primary_prediction"]["predicted_class"] == res_base["primary_prediction"]["predicted_class"]
    assert res_xai["primary_prediction"]["probabilities"] == res_base["primary_prediction"]["probabilities"]
    assert res_xai["primary_prediction"]["risk_assessment"] == res_base["primary_prediction"]["risk_assessment"]
    assert res_xai["primary_prediction"]["top_factors"] == res_base["primary_prediction"]["top_factors"]
    assert res_xai["explanation"]["feature_importances"] == res_base["explanation"]["feature_importances"]


def test_history_document_persistence_and_frontend_contract_consistency(client):
    """
    Verify compact MongoDB history persistence preserves Phase 6B SHAP/LIME summaries
    without bloating documents or breaking existing frontend Screen 5/6/History keys.
    """
    import json
    from pathlib import Path
    from app.services.prediction_service import PredictionService

    resp = client.post(
        "/api/v1/predictions/run",
        json={
            "dataset_id": "logistics_delivery_delay",
            "target_column": "delivery_delayed",
            "task_type": "classification",
        },
    )
    assert resp.status_code == 200
    result = resp.get_json()["data"]

    # Logistics: 'delayed' < 'on_time' alphabetically -> verify positive_class='delayed' alignment
    assert result["metrics"]["positive_class"] == "delayed"
    assert result["explanation"]["shap"]["positive_class"] == "delayed"
    assert result["explanation"]["lime"]["positive_class"] == "delayed"
    assert result["primary_prediction"]["shap_explanation"]["positive_class"] == "delayed"
    assert result["primary_prediction"]["lime_explanation"]["positive_class"] == "delayed"

    # Build compact history doc as stored in MongoDB
    svc = PredictionService()
    doc = svc._build_history_document(result, "pred_test123456")
    serialized_bytes = len(json.dumps(doc).encode("utf-8"))
    assert serialized_bytes < 50_000, f"History doc unexpectedly large: {serialized_bytes} bytes"

    assert doc["primary_prediction"]["shap_explanation"]["status"] == "ok"
    assert doc["primary_prediction"]["lime_explanation"]["status"] == "ok"
    assert "lime_tabular" in doc["explanation_summary"]["available_methods"]
    assert "shap_linear_explainer" in doc["explanation_summary"]["available_methods"]
    for sample in doc["holdout_evaluation"]["predictions_sample"]:
        assert sample["shap_explanation"]["status"] == "ok"
        assert "lime_explanation" not in sample

    # Verify frontend bundle still maps existing fields cleanly (Phase 5/6B parity)
    bundle_text = (
        Path(__file__).resolve().parents[2] / "frontend" / "dist" / "app.bundle.js"
    ).read_text(encoding="utf-8")
    for expected_key in (
        "feature_importances",
        "top_factors",
        "positive_risk_class",
        "positive_class",
        "risk_distribution",
        "reconstructResultFromHistoryRecord",
    ):
        assert expected_key in bundle_text


@pytest.mark.parametrize(
    ("dataset_id", "target_column", "task_type"),
    [
        ("healthcare_clinical_risk", "readmission_risk", "classification"),
        ("agriculture_crop_yield", "yield_tons_per_hectare", "regression"),
    ],
)
def test_lime_categorical_integrity_across_perturbations_and_unseen_category(
    dataset_id: str,
    target_column: str,
    task_type: str,
):
    """
    Verify every categorical feature is explicitly declared in LimeTabularExplainer with
    categorical_features + categorical_names, perturbations never produce fractional or invalid
    category indices, TabularPreprocessor.transform receives valid decoded categories returning
    mutually exclusive one-hot encodings, and unseen test categories map safely to '__OTHER__'.
    """
    import numpy as np
    from lime.lime_tabular import LimeTabularExplainer

    from app.ml.dataset import parse_csv_text, split_train_test, validate_and_prepare_dataset
    from app.ml.library import load_library_dataset_csv
    from app.ml.models import LogisticRegressionClassifier, RidgeLinearRegressor
    from app.ml.preprocessing import TabularPreprocessor
    from app.ml.risk_mapping import resolve_positive_risk_class

    _, csv_text = load_library_dataset_csv(dataset_id)
    headers, rows = parse_csv_text(csv_text)
    feature_columns, valid_rows, targets, resolved_task = validate_and_prepare_dataset(
        headers=headers,
        rows=rows,
        target_column=target_column,
        requested_task_type=task_type,
    )
    x_train_raw, x_test_raw, y_train, _, _, _ = split_train_test(
        valid_rows, targets, task_type=resolved_task
    )
    primary_row_raw = dict(x_test_raw[0])

    preprocessor = TabularPreprocessor()
    x_train_enc = preprocessor.fit_transform(x_train_raw, feature_columns)
    assert len(preprocessor.categorical_features) >= 1

    if resolved_task == "classification":
        model = LogisticRegressionClassifier()
        model.fit(x_train_enc, [str(y) for y in y_train])
        pos_cls = resolve_positive_risk_class(model.classes_)
    else:
        model = RidgeLinearRegressor()
        model.fit(x_train_enc, [float(y) for y in y_train])
        pos_cls = None

    observed: dict = {
        "cat_features": None,
        "cat_names": None,
        "feature_names": None,
        "perturbed_batches": 0,
        "transformed_batches": 0,
    }
    orig_init = LimeTabularExplainer.__init__
    orig_explain = LimeTabularExplainer.explain_instance
    orig_transform = preprocessor.transform

    cat_slices: dict[str, list[int]] = {}
    for enc_idx, src_name in enumerate(preprocessor.encoded_to_source_feature):
        if src_name in preprocessor.categorical_features:
            cat_slices.setdefault(src_name, []).append(enc_idx)

    def spied_init(self, training_data, **kwargs):
        observed["cat_features"] = kwargs.get("categorical_features")
        observed["cat_names"] = kwargs.get("categorical_names")
        observed["feature_names"] = kwargs.get("feature_names")
        assert kwargs.get("discretize_continuous") is False
        return orig_init(self, training_data, **kwargs)

    def spied_explain(self, data_row, predict_fn, **kwargs):
        def checked_predict_fn(domain_matrix):
            arr = np.asarray(domain_matrix, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            observed["perturbed_batches"] += 1
            for cat_idx in observed["cat_features"]:
                col_vals = arr[:, cat_idx]
                assert np.all(np.isfinite(col_vals))
                # Strictly integer indices (no fractional LIME perturbations)
                assert np.all(np.abs(col_vals - np.round(col_vals)) == 0.0)
                n_vocab = len(observed["cat_names"][cat_idx])
                assert np.all((col_vals >= 0) & (col_vals < n_vocab))
            return predict_fn(domain_matrix)

        return orig_explain(self, data_row, checked_predict_fn, **kwargs)

    def checked_transform(raw_dicts):
        observed["transformed_batches"] += 1
        cat_names_by_col = {
            observed["feature_names"][idx]: vocab
            for idx, vocab in observed["cat_names"].items()
        }
        encoded = orig_transform(raw_dicts)
        for raw_d, enc_row in zip(raw_dicts, encoded):
            for c_col, idxs in cat_slices.items():
                assert str(raw_d[c_col]) in cat_names_by_col[c_col]
                onehot_vals = [enc_row[i] for i in idxs]
                assert all(v in (0.0, 1.0) for v in onehot_vals)
                expected_sum = 0.0 if raw_d[c_col] == "__OTHER__" else 1.0
                assert sum(onehot_vals) == expected_sum
        assert encoded[0] == pytest.approx(orig_transform([primary_row_raw])[0], abs=1e-9)
        return encoded

    with (
        patch("lime.lime_tabular.LimeTabularExplainer.__init__", spied_init),
        patch("lime.lime_tabular.LimeTabularExplainer.explain_instance", spied_explain),
        patch.object(preprocessor, "transform", checked_transform),
    ):
        lime_meta, lime_primary = adv_xai.compute_lime_primary_explanation(
            task_type=resolved_task,
            model=model,
            preprocessor=preprocessor,
            x_train_raw=x_train_raw,
            primary_row_raw=primary_row_raw,
            positive_class=pos_cls,
        )

    assert lime_meta["status"] == "ok"
    assert lime_primary["status"] == "ok"
    assert observed["perturbed_batches"] >= 1
    assert observed["transformed_batches"] >= 1

    expected_cat_indices = list(
        range(
            len(preprocessor.numerical_features),
            len(preprocessor.numerical_features) + len(preprocessor.categorical_features),
        )
    )
    assert observed["cat_features"] == expected_cat_indices
    for cat_idx in expected_cat_indices:
        col_name = observed["feature_names"][cat_idx]
        expected_vocab = list(preprocessor._cat_stats[col_name]["categories"])
        if "__OTHER__" not in expected_vocab:
            expected_vocab.append("__OTHER__")
        assert observed["cat_names"][cat_idx] == expected_vocab

    # Unseen category fallback check: routes safely to '__OTHER__' without crashing or NaNs
    unseen_row = dict(primary_row_raw)
    first_cat = preprocessor.categorical_features[0]
    unseen_row[first_cat] = "UNSEEN_CATEGORY_VALUE"
    unseen_meta, unseen_primary = adv_xai.compute_lime_primary_explanation(
        task_type=resolved_task,
        model=model,
        preprocessor=preprocessor,
        x_train_raw=x_train_raw,
        primary_row_raw=unseen_row,
        positive_class=pos_cls,
    )
    assert unseen_meta["status"] == "ok"
    assert unseen_primary["status"] == "ok"
    matching = [f for f in unseen_primary["top_factors"] if f["feature"] == first_cat]
    assert matching and matching[0]["rule"] == f"{first_cat}=__OTHER__"


def test_all_12_builtin_sectors_shap_and_lime_integrity():
    """
    Verify all 12 built-in sectors (mixed numerical/categorical classification and regression)
    succeed end-to-end with exact SHAP additivity, proper source-feature aggregation,
    positive-class alignment, and high-fidelity LIME explanations.
    """
    from app.ml.library import list_library_datasets, load_library_dataset_csv

    builtin_datasets = [ds for ds in list_library_datasets() if ds.get("origin") == "built_in"]
    assert len(builtin_datasets) == 12

    for ds in builtin_datasets:
        _, csv_text = load_library_dataset_csv(ds["id"])
        res = run_tabular_risk_pipeline(
            target_column=ds["target_column"],
            csv_text=csv_text,
            task_type=ds["task_type"],
        )

        shap_meta = res["explanation"]["shap"]
        lime_meta = res["explanation"]["lime"]
        shap_primary = res["primary_prediction"]["shap_explanation"]
        lime_primary = res["primary_prediction"]["lime_explanation"]

        assert shap_meta["status"] == "ok", f"SHAP failed for sector {ds['sector']}"
        assert lime_meta["status"] == "ok", f"LIME failed for sector {ds['sector']}"
        assert shap_primary["status"] == "ok"
        assert lime_primary["status"] == "ok"

        # SHAP source-feature aggregation matches original feature schema
        expected_features = {h for h in ds["headers"] if h != ds["target_column"]}
        shap_features = {f["feature"] for f in shap_meta["global_importances"]}
        assert shap_features == expected_features
        for factor in lime_primary["top_factors"]:
            assert factor["feature"] in expected_features

        # Exact additivity on primary prediction and every holdout row
        assert shap_primary["additivity_error"] < 1e-4
        for holdout_row in res["predictions"]:
            assert holdout_row["shap_explanation"]["additivity_error"] < 1e-4
            assert "lime_explanation" not in holdout_row

        if ds["task_type"] == "classification":
            pos_cls = res["metrics"]["positive_class"]
            assert shap_meta["positive_class"] == pos_cls
            assert shap_primary["positive_class"] == pos_cls
            assert lime_meta["positive_class"] == pos_cls
            assert lime_primary["positive_class"] == pos_cls
            assert shap_meta["target_space"] in {"log_odds", "class_logit"}
        else:
            assert shap_meta["target_space"] == "target_units"
            assert shap_meta["positive_class"] is None
            assert lime_meta["positive_class"] is None
            assert lime_primary["local_fidelity_r2"] > 0.85


